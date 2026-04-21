package com.example.coursera.ui.main;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Log;

import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.nnapi.NnApiDelegate;
import org.tensorflow.lite.gpu.GpuDelegate;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;

/**
 * UNet 세그멘테이션 모델의 추론을 담당하는 ViewModel.
 *
 * ViewModel은 Activity/Fragment의 생명주기와 분리되어,
 * 화면 회전 등으로 Activity가 재생성되어도 모델과 상태가 유지된다.
 *
 * 주요 역할:
 *  1. TFLite UNet 모델 로드 및 delegate(NNAPI/GPU/CPU) 초기화
 *  2. 카메라/영상 프레임을 받아 세그멘테이션 추론 실행
 *  3. 결과 마스크 Bitmap과 추론 시간을 LiveData로 UI에 전달
 */
public class MainViewModel extends ViewModel {

    private static final String TAG = "UNET_CHECK";

    // ── UNet 모델 입력 규격 ───────────────────────────────────
    // 모델이 요구하는 입력 이미지 크기: 128×96, RGB 3채널
    private static final int INPUT_HEIGHT  = 96;
    private static final int INPUT_WIDTH   = 128;
    private static final int INPUT_CHANNEL = 3;

    // 모델 출력 클래스 수 (배경 포함 23개 클래스)
    private static final int NUM_CLASSES = 23;

    // ── 클래스별 시각화 색상 팔레트 ──────────────────────────
    // 인덱스 = 클래스 번호, 값 = ARGB 색상
    // 0번(배경)은 투명(0x00000000)으로 설정해 원본 영상이 보이게 함
    // AA = alpha 170 (약 67% 불투명) → 반투명 오버레이 효과
    private static final int[] CLASS_COLORS = {
            0x00000000, // 0:  배경        (투명 - 원본 영상 표시)
            0xAAFF0000, // 1:  빨강
            0xAA00FF00, // 2:  초록
            0xAA0000FF, // 3:  파랑
            0xAAFFFF00, // 4:  노랑
            0xAAFF00FF, // 5:  마젠타
            0xAA00FFFF, // 6:  시안
            0xAAFF8000, // 7:  주황
            0xAA8000FF, // 8:  보라
            0xAA0080FF, // 9:  하늘
            0xAAFF0080, // 10: 핫핑크
            0xAA80FF00, // 11: 연두
            0xAA00FF80, // 12: 민트
            0xAA804000, // 13: 갈색
            0xAA408000, // 14: 올리브
            0xAA004080, // 15: 남색
            0xAA800040, // 16: 와인
            0xAA008040, // 17: 청록
            0xAA400080, // 18: 남보라
            0xAAFF8080, // 19: 연빨강
            0xAA80FF80, // 20: 연초록
            0xAA8080FF, // 21: 연파랑
            0xAAFFFF80, // 22: 연노랑
    };

    // ── Delegate 선택 열거형 ──────────────────────────────────
    /**
     * TFLite 추론 백엔드 종류.
     *
     * NNAPI : Android Neural Networks API. 기기의 DSP/NPU/GPU 등
     *         하드웨어 가속기를 자동으로 선택해 추론.
     *         지원하지 않는 ops는 CPU로 자동 분기(setUseNnapiCpu).
     *
     * GPU   : OpenGL ES 기반 GPU 가속. float32 전용이므로
     *         int8 quantized 모델은 setPrecisionLossAllowed(true)로
     *         float32 변환을 허용해야 함.
     *
     * CPU   : 멀티스레드 CPU 추론. 가장 범용적이며 폴백 기본값.
     */
    public enum DelegateType { NNAPI, GPU, CPU }

    // ── 동시성 제어 ───────────────────────────────────────────
    /**
     * TFLite Interpreter는 thread-safe하지 않다.
     * 여러 스레드가 동시에 run()을 호출하면 SIGSEGV crash가 발생하므로
     * 모든 tflite 접근(추론/해제)을 이 lock으로 직렬화한다.
     */
    private final Object tfliteLock = new Object();

    // TFLite 인터프리터 인스턴스 (추론 실행 주체)
    private Interpreter tflite;

    // 각 delegate 인스턴스 (사용 후 반드시 close() 필요)
    private NnApiDelegate nnApiDelegate = null;
    private GpuDelegate   gpuDelegate   = null;

    // ── LiveData (UI ↔ ViewModel 데이터 통신) ─────────────────
    /**
     * 현재 실제로 사용 중인 delegate 이름.
     * 예: "NNAPI", "GPU", "CPU (fallback)"
     * NNAPI/GPU 초기화 실패 시 CPU 폴백 후 "CPU (fallback)"으로 갱신됨.
     */
    private final MutableLiveData<String> _delegateLabel = new MutableLiveData<>();
    public  final LiveData<String>         delegateLabel  = _delegateLabel;

    /**
     * 세그멘테이션 결과 마스크 Bitmap.
     * 128×96 크기의 ARGB_8888 Bitmap으로,
     * 각 픽셀은 해당 위치의 클래스 색상(CLASS_COLORS)으로 채워짐.
     * OverlayView에서 영상 위에 반투명 오버레이로 그려짐.
     */
    private final MutableLiveData<Bitmap> _mask = new MutableLiveData<>();
    public  final LiveData<Bitmap>         mask  = _mask;

    /**
     * 한 프레임 추론에 걸린 시간 (밀리초).
     * tflite.run() 호출 전후의 System.currentTimeMillis() 차이.
     * UI의 TextView에 표시되어 성능 비교에 활용됨.
     */
    private final MutableLiveData<Long> _inferenceTime = new MutableLiveData<>();
    public  final LiveData<Long>         inferenceTime  = _inferenceTime;

    // ── 모델 초기화 ───────────────────────────────────────────
    /**
     * TFLite 모델을 로드하고 요청된 delegate로 Interpreter를 초기화한다.
     *
     * 실행 흐름:
     *  1. 기존 Interpreter/delegate 해제 (재선택 시 메모리 누수 방지)
     *  2. assets에서 unet.tflite 파일을 메모리 맵으로 로드
     *  3. 백그라운드 스레드에서 delegate 초기화 시도
     *     - NNAPI/GPU 실패 시 CPU로 자동 폴백
     *  4. 완료 후 InitCallback.onComplete() 호출
     *     → MainActivity에서 player.play() 및 분석 루프 시작
     *
     * @param context   모델 파일 접근용 Context
     * @param requested 사용자가 선택한 delegate 종류
     * @param callback  초기화 완료 후 UI 스레드 복귀용 콜백
     */
    public void initSegmentor(Context context, DelegateType requested, InitCallback callback) {
        // 이전에 사용하던 Interpreter와 delegate를 먼저 안전하게 해제
        releaseTflite();

        // assets/unet.tflite를 MappedByteBuffer로 로드
        // MappedByteBuffer: 파일을 메모리에 직접 매핑 → 복사 없이 빠른 접근
        MappedByteBuffer modelBuffer;
        try {
            modelBuffer = loadModelFile(context, "unet.tflite");
        } catch (IOException e) {
            Log.e(TAG, "Model load failed", e);
            if (callback != null) callback.onComplete(false);
            return;
        }

        // delegate 초기화는 시간이 걸릴 수 있으므로 백그라운드 스레드에서 실행
        new Thread(() -> {
            if (requested == DelegateType.NNAPI) {
                if (!tryInitNnapi(modelBuffer)) {
                    // NNAPI 초기화 실패 → CPU로 폴백
                    Log.w(TAG, "NNAPI failed → fallback to CPU");
                    tryInitCpu(modelBuffer);
                }
            } else if (requested == DelegateType.GPU) {
                if (!tryInitGpu(modelBuffer)) {
                    // GPU 초기화 실패 → CPU로 폴백
                    Log.w(TAG, "GPU failed → fallback to CPU");
                    tryInitCpu(modelBuffer);
                }
            } else {
                // CPU 직접 선택
                tryInitCpu(modelBuffer);
            }

            // 초기화 성공 시 실제 모델 입출력 shape를 로그로 확인
            // 예상: Input [1, 96, 128, 3], Output [1, 96, 128, 23]
            if (tflite != null) {
                Log.d(TAG, "Input  shape: " + Arrays.toString(tflite.getInputTensor(0).shape()));
                Log.d(TAG, "Output shape: " + Arrays.toString(tflite.getOutputTensor(0).shape()));
            }

            // 초기화 완료를 MainActivity에 알림 (성공 여부 포함)
            if (callback != null) callback.onComplete(tflite != null);
        }).start();
    }

    // ── NNAPI Delegate 초기화 ────────────────────────────────
    /**
     * NNAPI delegate로 TFLite Interpreter를 초기화한다.
     *
     * NNAPI(Android Neural Networks API)는 Android 8.1(API 27)부터 지원되며,
     * 기기에 탑재된 DSP/NPU/HTA 등 하드웨어 가속기를 자동으로 활용한다.
     *
     * 핵심 옵션:
     * - setUseNnapiCpu(true): NNAPI가 지원하지 않는 ops를 CPU로 분기 허용.
     *   이 옵션 없이는 지원 안 되는 op 하나만 있어도 전체 초기화가 실패함.
     * - setExecutionPreference(SUSTAINED_SPEED): 지속적인 영상 처리에 적합한
     *   성능 모드. 발열 제한 없이 일정한 추론 속도를 유지.
     * - accelerator 미지정: 기기가 알아서 최적 가속기 선택.
     *
     * @param modelBuffer 로드된 TFLite 모델 버퍼
     * @return 초기화 성공 여부
     */
    private boolean tryInitNnapi(MappedByteBuffer modelBuffer) {
        try {
            NnApiDelegate.Options nnOptions = new NnApiDelegate.Options();
            // 지속적인 추론에 적합한 성능 모드 설정
            nnOptions.setExecutionPreference(
                    NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED);
            // 지원 안 되는 ops를 CPU로 분기 허용 → 다양한 기기 호환성 확보
            nnOptions.setUseNnapiCpu(true);

            nnApiDelegate = new NnApiDelegate(nnOptions);

            Interpreter.Options options = new Interpreter.Options();
            options.addDelegate(nnApiDelegate);
            // CPU 분기 ops 처리용 스레드 수
            options.setNumThreads(4);

            tflite = new Interpreter(modelBuffer, options);
            _delegateLabel.postValue("NNAPI");
            Log.d(TAG, "Using NNAPI delegate");
            return true;
        } catch (Exception e) {
            Log.e(TAG, "NNAPI init failed: " + e.getMessage());
            // 생성된 delegate가 있으면 반드시 해제 (메모리 누수 방지)
            if (nnApiDelegate != null) { nnApiDelegate.close(); nnApiDelegate = null; }
            tflite = null;
            return false;
        }
    }

    // ── GPU Delegate 초기화 ───────────────────────────────────
    /**
     * GPU delegate로 TFLite Interpreter를 초기화한다.
     *
     * TFLite GPU delegate는 OpenGL ES 3.1 / OpenCL 기반으로 동작하며,
     * 행렬 연산이 많은 CNN 모델(UNet 포함)에서 CPU 대비 빠른 추론이 가능하다.
     *
     * 주의사항:
     * - GPU delegate는 기본적으로 float32 전용이다.
     * - 현재 모델(unet.tflite)은 int8 quantized 모델이므로,
     *   setPrecisionLossAllowed(true)로 float32 변환을 허용해야 한다.
     *   이로 인해 약간의 정확도 손실이 있을 수 있으나 실용적으로 무시 가능.
     * - Set-top box의 Amlogic GPU 등 임베디드 GPU에서도 동작 가능.
     *   단, GPU 드라이버 미지원 시 CPU로 폴백됨.
     *
     * @param modelBuffer 로드된 TFLite 모델 버퍼
     * @return 초기화 성공 여부
     */
    private boolean tryInitGpu(MappedByteBuffer modelBuffer) {
        try {
            GpuDelegate.Options gpuOptions = new GpuDelegate.Options();
            // int8 quantized 모델을 float32로 자동 변환 허용
            // GPU delegate는 float32만 처리 가능하므로 이 옵션 필수
            gpuOptions.setPrecisionLossAllowed(true);
            gpuDelegate = new GpuDelegate(gpuOptions);

            Interpreter.Options options = new Interpreter.Options();
            options.addDelegate(gpuDelegate);
            options.setNumThreads(4);

            tflite = new Interpreter(modelBuffer, options);
            _delegateLabel.postValue("GPU");
            Log.d(TAG, "Using GPU delegate");
            return true;
        } catch (Exception e) {
            Log.e(TAG, "GPU init failed: " + e.getMessage());
            if (gpuDelegate != null) { gpuDelegate.close(); gpuDelegate = null; }
            tflite = null;
            return false;
        }
    }

    // ── CPU 초기화 ────────────────────────────────────────────
    /**
     * CPU(XNNPACK)로 TFLite Interpreter를 초기화한다.
     *
     * TFLite CPU 백엔드는 내부적으로 XNNPACK을 사용해
     * ARM NEON 등 SIMD 명령어로 최적화된 추론을 수행한다.
     * NNAPI/GPU가 실패할 경우의 최종 폴백으로 동작하며,
     * 모든 Android 기기에서 안정적으로 동작한다.
     *
     * setNumThreads(4): 4개 스레드로 병렬 추론.
     * 코어 수에 따라 조정 가능하나 4개가 일반적인 균형점.
     *
     * @param modelBuffer 로드된 TFLite 모델 버퍼
     */
    private void tryInitCpu(MappedByteBuffer modelBuffer) {
        try {
            Interpreter.Options options = new Interpreter.Options();
            options.setNumThreads(4);
            tflite = new Interpreter(modelBuffer, options);
            // 폴백임을 UI에 명시
            _delegateLabel.postValue("CPU (fallback)");
            Log.d(TAG, "Using CPU");
        } catch (Exception e) {
            Log.e(TAG, "CPU init error", e);
            tflite = null;
        }
    }

    // ── 프레임 추론 처리 ─────────────────────────────────────
    /**
     * 영상 프레임 Bitmap을 받아 UNet 세그멘테이션 추론을 실행한다.
     *
     * MainActivity의 analysisRunnable에서 150ms마다 호출됨.
     * 추론은 새 스레드에서 실행되며, tfliteLock으로 동시 접근을 차단한다.
     *
     * 실행 흐름:
     *  1. Bitmap → uint8 ByteBuffer 변환 (128×96×3)
     *  2. 출력 버퍼 할당: int8[1][96][128][23]
     *  3. tflite.run() 호출 → 추론 시간 측정
     *  4. 출력 텐서에 argmax 적용 → 클래스별 색상 Bitmap 생성
     *  5. LiveData로 마스크와 추론 시간 전달
     *
     * @param bitmap 영상에서 캡처한 프레임 (임의 크기 가능, 내부에서 리사이즈)
     */
    public void processFrame(Bitmap bitmap) {
        // Interpreter가 초기화되지 않은 경우 무시
        if (tflite == null) return;

        new Thread(() -> {
            // tflite.run()은 thread-safe하지 않으므로 반드시 lock 획득 후 실행
            // lock 대기 중 다른 프레임 추론이 완료될 때까지 블로킹됨
            synchronized (tfliteLock) {
                // lock 획득 후 재확인 (releaseTflite()가 먼저 실행됐을 수 있음)
                if (tflite == null) return;

                try {
                    // 1단계: Bitmap을 모델 입력 형식(uint8 ByteBuffer)으로 변환
                    ByteBuffer inputBuffer = bitmapToByteBuffer(bitmap);

                    // 2단계: 모델의 실제 출력 shape 조회 [1, H, W, C]
                    int[] outShape = tflite.getOutputTensor(0).shape();
                    int outH = outShape[1]; // 96
                    int outW = outShape[2]; // 128
                    int outC = outShape[3]; // 23 (클래스 수)

                    // int8 출력 버퍼 할당: [batch=1][height][width][classes]
                    // TFLite quantized 모델의 출력은 int8(-128~127) 범위
                    byte[][][][] outputBuffer = new byte[1][outH][outW][outC];

                    // 3단계: 추론 실행 및 시간 측정
                    long startMs = System.currentTimeMillis();
                    tflite.run(inputBuffer, outputBuffer);
                    long elapsedMs = System.currentTimeMillis() - startMs;

                    // 추론 시간을 UI로 전달 (postValue: 백그라운드 스레드에서 안전)
                    _inferenceTime.postValue(elapsedMs);

                    // 4단계: 출력 텐서 → argmax → 색상 Bitmap 변환
                    Bitmap maskBitmap = outputToBitmap(outputBuffer, outH, outW, outC);

                    // 마스크 Bitmap을 UI로 전달 → OverlayView에서 그려짐
                    _mask.postValue(maskBitmap);

                } catch (Exception e) {
                    Log.e(TAG, "Inference error", e);
                }
            }
        }).start();
    }

    // ── Bitmap → ByteBuffer 변환 ─────────────────────────────
    /**
     * Bitmap을 TFLite 모델 입력용 uint8 ByteBuffer로 변환한다.
     *
     * 모델 입력 규격: [1, 96, 128, 3] uint8
     * - 1: batch size
     * - 96×128: 입력 해상도
     * - 3: RGB 채널
     *
     * Quantization 정보:
     * - 모델의 입력 quantization: scale=0.003921568 (≈1/255), zero_point=0
     * - 즉 실제값 = scale × uint8값 → float [0.0, 1.0]으로 내부 변환
     * - 따라서 raw uint8 픽셀값(0~255)을 그대로 넣으면 됨 (/255 불필요)
     *
     * @param bitmap 입력 Bitmap (임의 크기)
     * @return 모델에 바로 넣을 수 있는 uint8 ByteBuffer
     */
    private ByteBuffer bitmapToByteBuffer(Bitmap bitmap) {
        // 1바이트(uint8) × H × W × C 크기의 직접 버퍼 할당
        // allocateDirect: JVM 힙 외부에 할당 → JNI 경계 복사 없이 TFLite에 직접 전달
        ByteBuffer buffer = ByteBuffer.allocateDirect(
                1 * INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNEL);
        buffer.order(ByteOrder.nativeOrder()); // 기기 native byte order 설정

        // 입력 크기와 다르면 128×96으로 리사이즈
        Bitmap scaled = (bitmap.getWidth() == INPUT_WIDTH && bitmap.getHeight() == INPUT_HEIGHT)
                ? bitmap
                : Bitmap.createScaledBitmap(bitmap, INPUT_WIDTH, INPUT_HEIGHT, true);

        // 픽셀 배열로 한 번에 읽기 (픽셀별 getPixel() 호출보다 훨씬 빠름)
        int[] pixels = new int[INPUT_WIDTH * INPUT_HEIGHT];
        scaled.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT);

        // ARGB int 픽셀을 RGB uint8 바이트로 분리해 버퍼에 순서대로 저장
        // Android 픽셀 형식: 0xAARRGGBB
        for (int pixel : pixels) {
            buffer.put((byte) ((pixel >> 16) & 0xFF)); // R: 비트 16-23 추출
            buffer.put((byte) ((pixel >>  8) & 0xFF)); // G: 비트 8-15 추출
            buffer.put((byte) ( pixel        & 0xFF)); // B: 비트 0-7 추출
        }

        // 버퍼 position을 0으로 되돌려 TFLite가 처음부터 읽을 수 있게 함
        buffer.rewind();
        return buffer;
    }

    // ── 출력 텐서 → 마스크 Bitmap 변환 ──────────────────────
    /**
     * TFLite 출력 텐서에 argmax를 적용해 세그멘테이션 마스크 Bitmap을 생성한다.
     *
     * 출력 텐서 형식: int8[1][H][W][C]
     * - 각 픽셀(y, x)마다 C개의 클래스 점수(logit)가 있음
     * - int8 범위: -128~127 (quantized logit)
     * - argmax: 가장 높은 점수를 가진 클래스 인덱스 선택
     *
     * int8 비교 주의사항:
     * - Java의 byte는 signed(-128~127)이므로 & 0xFF 없이 직접 대소 비교 가능
     * - & 0xFF를 하면 unsigned(0~255)로 변환되어 음수 logit 처리가 틀어짐
     *
     * @param output TFLite 추론 결과 [1][H][W][C]
     * @param h      출력 높이 (96)
     * @param w      출력 너비 (128)
     * @param c      클래스 수 (23)
     * @return 클래스 색상으로 채워진 ARGB_8888 Bitmap
     */
    private Bitmap outputToBitmap(byte[][][][] output, int h, int w, int c) {
        // 결과 마스크 Bitmap 생성 (128×96, ARGB_8888)
        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {

                // 현재 픽셀의 클래스 점수 중 최댓값 탐색 (argmax)
                int  maxClass = 0;
                byte maxVal   = output[0][y][x][0]; // 0번 클래스를 초기 최댓값으로

                for (int cls = 1; cls < c; cls++) {
                    if (output[0][y][x][cls] > maxVal) {
                        maxVal   = output[0][y][x][cls];
                        maxClass = cls; // 더 큰 점수의 클래스로 갱신
                    }
                }

                // 클래스 인덱스 → 팔레트 색상 매핑
                // 범위 초과 시 투명으로 처리 (방어 코드)
                int color = (maxClass < CLASS_COLORS.length)
                        ? CLASS_COLORS[maxClass]
                        : Color.TRANSPARENT;

                bmp.setPixel(x, y, color);
            }
        }

        return bmp;
    }

    // ── TFLite 모델 파일 로드 ────────────────────────────────
    /**
     * assets 폴더의 TFLite 모델 파일을 MappedByteBuffer로 로드한다.
     *
     * MappedByteBuffer 사용 이유:
     * - 파일을 메모리에 직접 매핑(mmap)하여 불필요한 데이터 복사를 없앰
     * - TFLite 공식 권장 방식으로, 모델 파일이 클수록 메모리 효율이 좋음
     *
     * @param context  assets 접근용 Context
     * @param fileName assets 폴더 내 모델 파일명 (예: "unet.tflite")
     * @return 모델이 매핑된 MappedByteBuffer
     * @throws IOException 파일 접근 실패 시
     */
    private MappedByteBuffer loadModelFile(Context context, String fileName) throws IOException {
        // AssetFileDescriptor: assets 파일의 파일 디스크립터 + 오프셋/길이 정보
        android.content.res.AssetFileDescriptor fd =
                context.getAssets().openFd(fileName);
        FileInputStream inputStream = new FileInputStream(fd.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        // 파일의 정확한 오프셋과 길이로 메모리 매핑
        // (APK 내 assets는 연속 메모리가 아닐 수 있어 오프셋 지정 필수)
        return fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                fd.getStartOffset(),
                fd.getDeclaredLength());
    }

    // ── 리소스 해제 ───────────────────────────────────────────
    /**
     * TFLite Interpreter와 delegate를 안전하게 해제한다.
     *
     * tfliteLock으로 보호하는 이유:
     * - processFrame()의 추론 스레드가 tflite.run() 실행 중일 때
     *   동시에 close()가 호출되면 SIGSEGV crash가 발생할 수 있음
     * - lock을 획득한 후 해제하면 추론 완료 후 안전하게 정리됨
     *
     * 호출 시점:
     * - initSegmentor() 재호출 시 (delegate 재선택)
     * - onCleared() (ViewModel 소멸, Activity 완전 종료 시)
     */
    private void releaseTflite() {
        synchronized (tfliteLock) {
            if (tflite != null)        { tflite.close();       tflite = null; }
            if (nnApiDelegate != null) { nnApiDelegate.close(); nnApiDelegate = null; }
            if (gpuDelegate != null)   { gpuDelegate.close();   gpuDelegate = null; }
        }
    }

    /**
     * ViewModel이 소멸될 때 호출됨 (Activity finish 또는 앱 종료).
     * TFLite 리소스를 해제해 메모리 누수를 방지한다.
     */
    @Override
    protected void onCleared() {
        super.onCleared();
        releaseTflite();
    }
}