package com.marusys.remote.courserayolo.domain.detector;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.RectF;
import android.util.Log;

import com.marusys.remote.courserayolo.data.model.DetectionResult;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.gpu.CompatibilityList;
import org.tensorflow.lite.gpu.GpuDelegate;
import org.tensorflow.lite.nnapi.NnApiDelegate;
import org.tensorflow.lite.support.common.FileUtil;
import org.tensorflow.lite.gpu.GpuDelegateFactory;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * YOLO기반 객체 탐지기 (TFLite 양자화 모델)
 *
 * [YOLO 전체 흐름 요약]
 *  1. 입력 이미지를 608×608로 리사이즈 (Letterbox 패딩)
 *  2. TFLite 모델이 19×19 그리드로 이미지를 나눔
 *  3. 각 그리드 셀마다 5개의 앵커(anchor) 박스 예측
 *  4. 각 앵커는 [tx, ty, tw, th, objectness, class0..class79] = 85개 값 출력
 *  5. 신뢰도 임계값 필터링 → NMS로 중복 박스 제거 → 최종 탐지 결과 반환
 */
public class YoloDetector {
    private static final String TAG = "YOLO_TIMING";

    // ── Delegate 선택 ──────────────────────────────────────────────
    // NONE  : CPU만 사용
    // GPU   : GPU delegate
    // NNAPI : NNAPI delegate (NPU/DSP 포함)
    public enum DelegateMode { NONE, GPU, NNAPI }

    private static final DelegateMode ACTIVE_DELEGATE = DelegateMode.NNAPI; // ★ 여기서 변경

    // ════════════════════════════════════════════════════════════════
    //  YOLO 모델 파라미터
    //
    //  INPUT_SIZE       : 모델 입력 해상도 (608×608)
    //  GRID_SIZE        : 입력을 19×19 격자로 나눔 → 608/19 ≈ 32px 셀 1개
    //  ANCHORS_PER_GRID : 셀 하나당 예측하는 앵커 박스 개수 (5개)
    //  NUM_CLASSES      : COCO 데이터셋 기준 80개 클래스
    //  VALUES_PER_ANCHOR: 앵커 하나당 출력 값 수 = 4(박스) + 1(객체도) + 80(클래스) = 85
    // ════════════════════════════════════════════════════════════════
    private final int INPUT_SIZE       = 608;
    private final int GRID_SIZE        = 19;
    private final int ANCHORS_PER_GRID = 5;
    private final int NUM_CLASSES      = 80;
    private final int VALUES_PER_ANCHOR = 5 + NUM_CLASSES; // 85

    /**
     * 앵커 박스 크기 (그리드 셀 단위)

     * 각 쌍은 [width, height] (그리드 셀 기준 배율)
     * 예: {9.77, 9.16} → 그리드 셀의 약 10배 크기인 큰 박스
     */
    private final float[][] ANCHORS = {
            {0.57273f, 0.67738f},  // 아주 작은 박스
            {1.87446f, 2.06253f},  // 작은 박스
            {3.33843f, 5.47434f},  // 세로로 긴 박스 (사람 등)
            {7.88282f, 3.52778f},  // 가로로 넓은 박스 (차량 등)
            {9.77052f, 9.16828f}   // 큰 정사각형 박스
    };
    // 신뢰도 임계값: objectness × class_conf 가 이 값 미만이면 탐지 무시
    private static final float CONF_THRESHOLD = 0.4f;
    // NMS IOU 임계값: 두 박스의 겹침 비율이 이 값 초과면 중복으로 판단해 제거
    private static final float NMS_THRESHOLD  = 0.4f;
    // 최종 출력할 최대 탐지 개수
    private static final int   MAX_DETECTIONS = 15;

    // ── 내부 상태 ───────────────────────────────────────────────────
    private final Interpreter tflite;       // TFLite 추론 엔진
    private GpuDelegate   gpuDelegate;      // GPU delegate (GPU 모드일 때만 사용)
    private NnApiDelegate nnApiDelegate;    // NNAPI delegate (NNAPI 모드일 때만 사용)

    // 양자화(Quantization) 파라미터
    // TFLite int8 모델은 실수값을 정수로 압축해서 저장하므로
    // 역변환 공식: float = (int8_value - zero_point) × scale
    private float OUTPUT_SCALE;
    private int   OUTPUT_ZERO_POINT;

    // 추론 시간 통계 (로그 주기 조절용)
    private long   totalInferenceMs = 0;
    private long   totalPreMs       = 0;
    private long   totalPostMs      = 0;
    private int    frameCount       = 0;
    private static final int LOG_INTERVAL = 30; // 30프레임마다 평균 출력

    private boolean diagDone = false;// 첫 프레임 진단 로그 중복 방지 플래그

    // ════════════════════════════════════════════════════════════════
    //  생성자: TFLite 인터프리터 초기화 및 Delegate 설정
    // ════════════════════════════════════════════════════════════════
    /**
     * @param context   Android Context (assets 파일 로딩에 필요)
     * @param modelPath assets 폴더 내 .tflite 모델 파일 경로
     */
    public YoloDetector(Context context, String modelPath) throws IOException {
        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(4); // CPU 스레드 수 (NONE 모드 또는 fallback 시 사용)

        // ACTIVE_DELEGATE에 따라 가속기 delegate를 선택해 추가
        switch (ACTIVE_DELEGATE) {
            case GPU: {
                CompatibilityList compatList = new CompatibilityList();
                if (compatList.isDelegateSupportedOnThisDevice()) {
                    // ✅ 수정: Options를 직접 생성 → GpuDelegateFactory 불필요
                    // Options 타입 변경
                    GpuDelegateFactory.Options gpuOptions = new GpuDelegateFactory.Options();
                    gpuOptions.setInferencePreference(
                            GpuDelegateFactory.Options.INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER);
                    gpuDelegate = new GpuDelegate(gpuOptions);
                    options.addDelegate(gpuDelegate);
                    Log.i(TAG, "✅ GPU delegate 활성화");
                } else {
                    Log.w(TAG, "⚠️ GPU delegate 미지원 → CPU fallback");
                }
                break;
            }
            case NNAPI: {
                NnApiDelegate.Options nnOptions = new NnApiDelegate.Options();
                // FP16 허용: 일부 연산을 16비트 부동소수점으로 실행 → 속도↑ 정확도 약간↓
                nnOptions.setAllowFp16(true);
                nnOptions.setExecutionPreference(
                        NnApiDelegate.Options.EXECUTION_PREFERENCE_FAST_SINGLE_ANSWER);
                nnApiDelegate = new NnApiDelegate(nnOptions);
                options.addDelegate(nnApiDelegate);
                Log.i(TAG, "✅ NNAPI delegate 활성화");
                break;
            }
            default:
                Log.i(TAG, "ℹ️ CPU only (delegate 없음)");
                break;
        }
        // .tflite 파일을 메모리 맵으로 로드하여 인터프리터 생성
        tflite = new Interpreter(FileUtil.loadMappedFile(context, modelPath), options);

        // 출력 텐서의 양자화 파라미터 추출 (역양자화에 사용)
        OUTPUT_SCALE      = tflite.getOutputTensor(0).quantizationParams().getScale();
        OUTPUT_ZERO_POINT = tflite.getOutputTensor(0).quantizationParams().getZeroPoint();

        Log.i(TAG, "Delegate mode   = " + ACTIVE_DELEGATE);
        Log.i(TAG, "Output dtype    = " + tflite.getOutputTensor(0).dataType());
        Log.i(TAG, "Output scale    = " + OUTPUT_SCALE);
        Log.i(TAG, "Output zeroPoint= " + OUTPUT_ZERO_POINT);
    }

    // ════════════════════════════════════════════════════════════════
    //  추론 진입점
    // ════════════════════════════════════════════════════════════════
    /**
     * 비트맵 이미지를 받아 YOLO 추론을 수행하고 탐지 결과 리스트를 반환한다.
     *
     * 전체 파이프라인: 전처리 → 추론 → 후처리
     *
     * @param bitmap 카메라 또는 이미지 소스에서 받은 원본 비트맵
     * @return 탐지된 객체들의 정보 (바운딩 박스, 클래스, 신뢰도)
     */
    public List<DetectionResult> detect(Bitmap bitmap) {
        int srcW = bitmap.getWidth();
        int srcH = bitmap.getHeight();

        // ── 1단계: 전처리 ──────────────────────────────────────────
        // 원본 이미지를 608×608 모델 입력 형식으로 변환
        long t0 = System.currentTimeMillis();
        ByteBuffer inputBuffer = preprocessLetterbox(bitmap);
        long t1 = System.currentTimeMillis();


        // ── 2단계: 추론 ────────────────────────────────────────────
        // 출력 버퍼 크기 = 19그리드 × 19그리드 × 5앵커 × 85값 (byte 단위, int8 양자화)
        ByteBuffer outputBuffer = ByteBuffer.allocateDirect(
                GRID_SIZE * GRID_SIZE * ANCHORS_PER_GRID * VALUES_PER_ANCHOR);
        outputBuffer.order(ByteOrder.nativeOrder());
        tflite.run(inputBuffer, outputBuffer);
        long t2 = System.currentTimeMillis();

        // ── 첫 프레임 진단 ─────────────────────────────────────────
        // 출력 텐서의 objectness 분포를 확인해 모델 동작 여부 진단
        if (!diagDone) {
            diagDone = true;
            printDiagnostics(outputBuffer);
        }

        // ── 3단계: 후처리 ──────────────────────────────────────────
        // 모델 출력에서 유효한 박스를 파싱하고 NMS 적용
        List<DetectionResult> result = postProcess(outputBuffer, srcW, srcH);
        long t3 = System.currentTimeMillis();

        // 5. 통계 누적 및 출력
        long preMs      = t1 - t0;
        long inferMs    = t2 - t1;
        long postMs     = t3 - t2;
        long totalMs    = t3 - t0;

        totalPreMs       += preMs;
        totalInferenceMs += inferMs;
        totalPostMs      += postMs;
        frameCount++;

        // 매 프레임 단위 로그
        Log.d(TAG, String.format("[%s][frame %d] pre=%dms infer=%dms post=%dms total=%dms | boxes=%d",
                ACTIVE_DELEGATE, frameCount, preMs, inferMs, postMs, totalMs, result.size()));

        // 30프레임마다 평균 로그
        if (frameCount % LOG_INTERVAL == 0) {
            Log.i(TAG, String.format("━━ [%s] %d프레임 평균 ━━ pre=%.1fms infer=%.1fms post=%.1fms",
                    ACTIVE_DELEGATE,
                    frameCount,
                    (float) totalPreMs       / frameCount,
                    (float) totalInferenceMs / frameCount,
                    (float) totalPostMs      / frameCount));
        }

        return result;
    }

    // ════════════════════════════════════════════════════════════════
    //  전처리: Letterbox 리사이즈
    // ════════════════════════════════════════════════════════════════
    /**
     * 원본 이미지를 608×608 입력 크기에 맞게 변환한다.
     *
     * [Letterbox란?]
     * 단순 stretch 리사이즈가 아닌, 원본 비율을 유지하면서
     * 빈 공간을 128(회색)로 패딩하는 방식.
     * → 가로/세로 비율이 달라도 객체 형태가 왜곡되지 않음
     *
     * 예) 1920×1080 이미지 → scale = 608/1920 ≈ 0.317
     *     nw=608, nh=342 → 위아래 (608-342)/2=133px 패딩
     *
     * 출력 형식: uint8 [608×608×3] (R,G,B 순서, 값 범위 0~255)
     * → int8 양자화 모델이지만 입력은 uint8로 받는 경우가 일반적
     */
    private ByteBuffer preprocessLetterbox(Bitmap bitmap) {
        int srcW = bitmap.getWidth();
        int srcH = bitmap.getHeight();

        // 원본 비율을 유지하면서 608 안에 들어오는 최대 scale 계산
        float scale = Math.min((float) INPUT_SIZE / srcW, (float) INPUT_SIZE / srcH);
        int nw = (int) (srcW * scale);
        int nh = (int) (srcH * scale);

        // 이미지가 가운데 오도록 오프셋(패딩) 계산
        int ox = (INPUT_SIZE - nw) / 2;
        int oy = (INPUT_SIZE - nh) / 2;

        // 리사이즈 후 픽셀 배열로 추출
        Bitmap resized = Bitmap.createScaledBitmap(bitmap, nw, nh, true);
        int[] pixels = new int[nw * nh];
        resized.getPixels(pixels, 0, nw, 0, 0, nw, nh);
        resized.recycle(); // 메모리 즉시 해제

        // 모델 입력 버퍼: 608×608×3 바이트 (RGB 채널)
        ByteBuffer buffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3);
        buffer.order(ByteOrder.nativeOrder());
        buffer.rewind();

        // 608×608 전체를 순회하며 픽셀 채움
        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                int px = x - ox; // 리사이즈 이미지 내 x 좌표
                int py = y - oy; // 리사이즈 이미지 내 y 좌표

                if (px >= 0 && px < nw && py >= 0 && py < nh) {
                    // 유효 픽셀: ARGB에서 R, G, B 채널만 추출
                    int pixel = pixels[py * nw + px];
                    buffer.put((byte) ((pixel >> 16) & 0xFF)); // R
                    buffer.put((byte) ((pixel >> 8)  & 0xFF)); // G
                    buffer.put((byte) ( pixel        & 0xFF)); // B
                } else {
                    // 패딩 영역: 중간 회색(128)으로 채움
                    // (0이나 255보다 128이 모델 입력 분포와 자연스럽게 어울림)
                    buffer.put((byte) 128);
                    buffer.put((byte) 128);
                    buffer.put((byte) 128);
                }
            }
        }
        return buffer;
    }

    // ════════════════════════════════════════════════════════════════
    //  후처리: YOLO 출력 파싱 + 좌표 변환 + NMS
    // ════════════════════════════════════════════════════════════════
    /**
     * 모델 출력 버퍼(int8)를 파싱해 실제 바운딩 박스 좌표를 계산한다.
     *
     * [YOLO 출력 구조]
     * 총 19×19×5 = 1805개의 앵커 각각에 대해 85개 값:
     *   index 0    : tx (박스 x 중심의 셀 내 오프셋, sigmoid 적용 전)
     *   index 1    : ty (박스 y 중심의 셀 내 오프셋, sigmoid 적용 전)
     *   index 2    : tw (앵커 대비 너비 로그 스케일)
     *   index 3    : th (앵커 대비 높이 로그 스케일)
     *   index 4    : objectness (이 셀에 객체가 있을 확률, sigmoid 적용 전)
     *   index 5~84 : 각 클래스 확률 (sigmoid 적용 전)
     *
     * [좌표 역변환 공식 - YOLOv2]
     *   bx = (sigmoid(tx) + col) × cellSize   ← 이미지 픽셀 단위
     *   by = (sigmoid(ty) + row) × cellSize
     *   bw = anchor_w × exp(tw) × cellSize
     *   bh = anchor_h × exp(th) × cellSize
     *
     * @param buffer 모델 출력 (int8 양자화)
     * @param srcW   원본 이미지 너비 (좌표 역변환 기준)
     * @param srcH   원본 이미지 높이
     */
    private List<DetectionResult> postProcess(ByteBuffer buffer, int srcW, int srcH) {
        List<DetectionResult> allBoxes = new ArrayList<>();
        buffer.rewind();
        // Letterbox 역변환에 필요한 파라미터
        float scale    = Math.min((float) INPUT_SIZE / srcW, (float) INPUT_SIZE / srcH);
        float ox       = (INPUT_SIZE - srcW * scale) / 2.0f;
        float oy       = (INPUT_SIZE - srcH * scale) / 2.0f;
        float cellSize = (float) INPUT_SIZE / GRID_SIZE;

        // ── 19×19 그리드 전체 순회 ──────────────────────────────────
        for (int row = 0; row < GRID_SIZE; row++) {
            for (int col = 0; col < GRID_SIZE; col++) {
                // 현재 셀(row, col)의 버퍼 시작 인덱스
                int cellBase = (row * GRID_SIZE + col) * (ANCHORS_PER_GRID * VALUES_PER_ANCHOR);

                // ── 셀 내 5개 앵커 각각 처리 ────────────────────────
                for (int a = 0; a < ANCHORS_PER_GRID; a++) {
                    int base = cellBase + a * VALUES_PER_ANCHOR;

                    // ① Objectness(객체 존재 확률) 빠른 필터링
                    // 역양자화 후 sigmoid 적용 → 0~1 범위의 확률값
                    // 0.3 미만이면 나머지 계산 생략 (성능 최적화)
                    float objConf = sigmoid(dequantize(buffer.get(base + 4)));
                    if (objConf < 0.3f) continue;

                    // ② 박스 좌표 원시값 읽기 (역양자화만, sigmoid/exp는 아래에서)
                    float tx = dequantize(buffer.get(base));
                    float ty = dequantize(buffer.get(base + 1));
                    float tw = dequantize(buffer.get(base + 2));
                    float th = dequantize(buffer.get(base + 3));

                    // ③ 클래스 확률 중 최댓값 탐색
                    // 80개 클래스 중 가장 높은 확률의 클래스를 선택
                    float maxClassConf = 0;
                    int classIdx = -1;
                    for (int c = 0; c < NUM_CLASSES; c++) {
                        float clConf = sigmoid(dequantize(buffer.get(base + 5 + c)));
                        if (clConf > maxClassConf) {
                            maxClassConf = clConf;
                            classIdx = c;
                        }
                    }

                    // ④ 최종 신뢰도 = objectness × 클래스 확률
                    // 임계값 미만이면 탐지 결과에서 제외
                    float score = objConf * maxClassConf;
                    if (score < CONF_THRESHOLD) continue;


                    // ⑤ YOLOv2 좌표 역변환 (모델 출력 → 이미지 픽셀 좌표)
                    //   bx: sigmoid(tx)로 0~1 범위 오프셋을 셀 위치(col)에 더함
                    //   by: 마찬가지로 row에 더함
                    //   bw/bh: 앵커 크기에 exp(tw/th) 배율 적용
                    float bx = (sigmoid(tx) + col) * cellSize;
                    float by = (sigmoid(ty) + row) * cellSize;
                    float bw = (float)(ANCHORS[a][0] * Math.exp(tw)) * cellSize;
                    float bh = (float)(ANCHORS[a][1] * Math.exp(th)) * cellSize;

                    // ⑥ Letterbox 역변환: 모델 좌표 → 원본 이미지 좌표
                    //   패딩(ox, oy)를 빼고 scale로 나눔
                    //   Math.max/min으로 이미지 경계를 벗어나지 않도록 클리핑
                    float x1 = Math.max(0f, Math.min((bx - bw/2f - ox) / scale, srcW));
                    float y1 = Math.max(0f, Math.min((by - bh/2f - oy) / scale, srcH));
                    float x2 = Math.max(0f, Math.min((bx + bw/2f - ox) / scale, srcW));
                    float y2 = Math.max(0f, Math.min((by + bh/2f - oy) / scale, srcH));

                    // ⑦ 유효하지 않은 박스 제거 (너비/높이가 0 이하인 경우)
                    if (x2 <= x1 || y2 <= y1) continue;

                    // 좌표를 0~1 정규화된 비율로 저장
                    /*
                    ex.
                    왼쪽 박스: x1=100, x2=300  →  left=0.05, right=0.15
                    오른쪽 박스: x1=1600, x2=1800  →  left=0.83, right=0.93
                    * */
                    allBoxes.add(new DetectionResult(
                            new RectF(x1/srcW, y1/srcH, x2/srcW, y2/srcH),
                            score, classIdx));
                }
            }
        }

        // ⑧ NMS(Non-Maximum Suppression)로 중복 박스 제거 후 반환
        return runPerClassNMS(allBoxes);
    }


    // ════════════════════════════════════════════════════════════════
    //  진단 로그: 출력 텐서의 objectness 분포 확인
    // ════════════════════════════════════════════════════════════════
    /**
     * 첫 프레임에서만 호출되는 진단 함수.
     * 모델이 올바르게 동작하는지 objectness 값의 분포를 확인한다.
     *
     * 정상 동작 시: 대부분 0에 가까운 낮은 값, 일부만 0.3~0.5 이상
     * 비정상 시: 모든 값이 동일하거나 너무 낮음 → 모델/입력 문제
     */
    private void printDiagnostics(ByteBuffer buffer) {
        buffer.rewind();
        int total = GRID_SIZE * GRID_SIZE * ANCHORS_PER_GRID;
        int above03 = 0, above05 = 0;
        float minC = 1f, maxC = 0f, sumC = 0f;

        for (int i = 0; i < total; i++) {
            float conf = sigmoid(dequantize(buffer.get(i * VALUES_PER_ANCHOR + 4)));
            sumC += conf;
            if (conf < minC) minC = conf;
            if (conf > maxC) maxC = conf;
            if (conf > 0.3f) above03++;
            if (conf > 0.5f) above05++;
        }
        Log.e(TAG, "━━ objConf 분포 ━━ min=" + f(minC) + " max=" + f(maxC)
                + " avg=" + f(sumC/total) + " | >0.3:" + above03 + " >0.5:" + above05);
        buffer.rewind();
    }


    // ════════════════════════════════════════════════════════════════
    //  유틸리티 함수들
    // ════════════════════════════════════════════════════════════════

    /**
     * 역양자화 (int8 → float)
     *
     * TFLite int8 양자화 모델은 float 값을 다음 공식으로 압축 저장:
     *   quantized = round(float / scale) + zero_point
     * 따라서 역변환:
     *   float = (quantized - zero_point) × scale
     *
     * @param v 모델이 출력한 int8 바이트 값 (Java에서는 signed byte)
     * @return 원래 float 값 (근사치)
     */
    private float dequantize(byte v) {
        return (v - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
    }

    /**
     * Sigmoid 함수: 임의의 실수 → 0~1 범위 확률로 변환
     *
     * σ(x) = 1 / (1 + e^(-x))
     *
     * YOLO에서 사용 용도:
     * - tx, ty → 셀 내 박스 중심 오프셋을 0~1로 제한 (셀을 벗어나지 않도록)
     * - objectness → 객체 존재 확률
     * - class conf → 각 클래스 확률
     */
    private float sigmoid(float x) {
        return (float)(1.0 / (1.0 + Math.exp(-x)));
    }

    private String f(float v) { return String.format("%.4f", v); }

    /**
     * 클래스별 NMS(Non-Maximum Suppression) 실행
     *
     * [NMS가 필요한 이유]
     * YOLO는 같은 객체를 여러 앵커/셀에서 중복 탐지할 수 있다.
     * NMS는 같은 클래스의 박스들 중 겹침(IOU)이 심한 것을 제거한다.
     *
     * [클래스별 NMS]
     * 다른 클래스끼리는 비교하지 않음 (사람 박스가 차 박스를 제거하면 안 됨)
     * 같은 클래스 내에서만 중복 제거 수행
     */
    private List<DetectionResult> runPerClassNMS(List<DetectionResult> results) {
        // 클래스 인덱스별로 탐지 결과 분류
        Map<Integer, List<DetectionResult>> byClass = new HashMap<>();
        for (DetectionResult r : results) {
            if (!byClass.containsKey(r.classIndex))
                byClass.put(r.classIndex, new ArrayList<>());
            byClass.get(r.classIndex).add(r);
        }

        // 각 클래스별로 NMS 실행 후 결과 합산
        List<DetectionResult> out = new ArrayList<>();
        for (List<DetectionResult> cls : byClass.values())
            out.addAll(runNMS(cls));

        // 신뢰도 높은 순으로 정렬 후 최대 개수 제한
        Collections.sort(out, (a, b) -> Float.compare(b.score, a.score));
        return out.size() > MAX_DETECTIONS ? new ArrayList<>(out.subList(0, MAX_DETECTIONS)) : out;
    }

    /**
     * 단일 클래스 내 NMS (Greedy NMS)
     *
     * [알고리즘]
     * 1. 신뢰도 내림차순 정렬
     * 2. 가장 높은 박스를 결과에 추가
     * 3. 남은 박스 중 결과 박스와 IOU > NMS_THRESHOLD인 것을 제거(suppressed)
     * 4. 제거되지 않은 박스 중 다음 최고점 박스로 반복
     *
     * 시간복잡도: O(n²) - 탐지 수가 적으므로 실용적
     */
    private List<DetectionResult> runNMS(List<DetectionResult> results) {
        Collections.sort(results, (a, b) -> Float.compare(b.score, a.score));
        boolean[] sup = new boolean[results.size()]; // true = 억제(제거)된 박스
        List<DetectionResult> out = new ArrayList<>();

        for (int i = 0; i < results.size(); i++) {
            if (sup[i]) continue;       // 이미 제거된 박스는 건너뜀
            out.add(results.get(i));    // 살아남은 박스 결과에 추가

            // 현재 박스와 겹치는 박스들을 억제
            for (int j = i + 1; j < results.size(); j++) {
                if (!sup[j] && iou(results.get(i).boundingBox, results.get(j).boundingBox) > NMS_THRESHOLD)
                    sup[j] = true;
            }
        }
        return out;
    }

    /**
     * IOU (Intersection over Union) 계산
     *
     * 두 박스가 얼마나 겹치는지를 0~1로 표현:
     *   IOU = 교집합 넓이 / 합집합 넓이
     *
     *   IOU = 0   : 전혀 겹치지 않음
     *   IOU = 1   : 완전히 같은 박스
     *   IOU > 0.4 : 같은 객체를 탐지한 중복 박스로 판단 (NMS_THRESHOLD)
     *
     * @param a 첫 번째 박스 (RectF: left, top, right, bottom)
     * @param b 두 번째 박스
     * @return IOU 값 (0.0 ~ 1.0)
     */
    private float iou(RectF a, RectF b) {
        // 교집합 영역 계산
        float iL = Math.max(a.left, b.left);
        float iT = Math.max(a.top,  b.top);
        float iR = Math.min(a.right, b.right);
        float iB = Math.min(a.bottom, b.bottom);

        if (iR <= iL || iB <= iT) return 0f; // 겹침 없음

        float inter = (iR - iL) * (iB - iT); // 교집합 넓이
        float areaA = (a.right - a.left) * (a.bottom - a.top); // 박스 A 넓이
        float areaB = (b.right - b.left) * (b.bottom - b.top); // 박스 B 넓이

        return inter / (areaA + areaB - inter); // IOU = 교집합 / 합집합
    }

    // ════════════════════════════════════════════════════════════════
    //  리소스 해제
    // ════════════════════════════════════════════════════════════════
    /**
     * TFLite 인터프리터와 delegate를 명시적으로 해제한다.
     * Activity/Fragment의 onDestroy() 등에서 반드시 호출해야 메모리 누수를 방지할 수 있다.
     */
    public void close() {
        tflite.close();
        if (gpuDelegate  != null) gpuDelegate.close();
        if (nnApiDelegate != null) nnApiDelegate.close();
    }
}