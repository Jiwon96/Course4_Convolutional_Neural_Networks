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

public class MainViewModel extends ViewModel {

    private static final String TAG = "UNET_CHECK";

    private static final int INPUT_HEIGHT  = 96;
    private static final int INPUT_WIDTH   = 128;
    private static final int INPUT_CHANNEL = 3;
    private static final int NUM_CLASSES   = 23;

    private static final int[] CLASS_COLORS = {
            0x00000000, 0xAAFF0000, 0xAA00FF00, 0xAA0000FF,
            0xAAFFFF00, 0xAAFF00FF, 0xAA00FFFF, 0xAAFF8000,
            0xAA8000FF, 0xAA0080FF, 0xAAFF0080, 0xAA80FF00,
            0xAA00FF80, 0xAA804000, 0xAA408000, 0xAA004080,
            0xAA800040, 0xAA008040, 0xAA400080, 0xAAFF8080,
            0xAA80FF80, 0xAA8080FF, 0xAAFFFF80,
    };

    // ── Delegate 종류 ─────────────────────────────────────────
    public enum DelegateType { NNAPI, GPU, CPU }
    // isProcessing 제거하고 lock 객체로 교체
    private final Object tfliteLock = new Object();
    private Interpreter tflite;
    private NnApiDelegate nnApiDelegate = null;
    private GpuDelegate   gpuDelegate   = null;
    private boolean isProcessing = false;

    // 현재 사용 중인 delegate를 UI에 알려주는 LiveData
    private final MutableLiveData<String> _delegateLabel = new MutableLiveData<>();
    public  final LiveData<String>         delegateLabel  = _delegateLabel;

    private final MutableLiveData<Bitmap> _mask = new MutableLiveData<>();
    public  final LiveData<Bitmap>         mask  = _mask;
    // LiveData 추가 (기존 _mask 선언 아래에)
    private final MutableLiveData<Long> _inferenceTime = new MutableLiveData<>();
    public  final LiveData<Long>         inferenceTime  = _inferenceTime;

    // ── 초기화 (delegate 선택) ────────────────────────────────
    // initSegmentor에 콜백 추가
    public void initSegmentor(Context context, DelegateType requested, InitCallback callback) {
        releaseTflite();

        MappedByteBuffer modelBuffer;
        try {
            modelBuffer = loadModelFile(context, "unet.tflite");
        } catch (IOException e) {
            Log.e(TAG, "Model load failed", e);
            if (callback != null) callback.onComplete(false);
            return;
        }

        new Thread(() -> {
            if (requested == DelegateType.NNAPI) {
                if (!tryInitNnapi(modelBuffer)) {
                    Log.w(TAG, "NNAPI failed → fallback to CPU");
                    tryInitCpu(modelBuffer);
                }
            } else if (requested == DelegateType.GPU) {
                if (!tryInitGpu(modelBuffer)) {
                    Log.w(TAG, "GPU failed → fallback to CPU");
                    tryInitCpu(modelBuffer);
                }
            } else {
                tryInitCpu(modelBuffer);
            }

            if (tflite != null) {
                Log.d(TAG, "Input  shape: " + Arrays.toString(tflite.getInputTensor(0).shape()));
                Log.d(TAG, "Output shape: " + Arrays.toString(tflite.getOutputTensor(0).shape()));
            }

            if (callback != null) callback.onComplete(tflite != null);
        }).start();
    }

    // ── NNAPI 초기화 시도 ────────────────────────────────────
    private boolean tryInitNnapi(MappedByteBuffer modelBuffer) {
        try {
            NnApiDelegate.Options nnOptions = new NnApiDelegate.Options();
            nnOptions.setExecutionPreference(
                    NnApiDelegate.Options.EXECUTION_PREFERENCE_SUSTAINED_SPEED);
            // ▼ Qualcomm DSP 가속기 명시
            nnOptions.setAcceleratorName("qti-dsp");
            // ▼ 지원 안 되는 ops는 CPU로 분기 허용 (핵심)
            nnOptions.setUseNnapiCpu(true);

            nnApiDelegate = new NnApiDelegate(nnOptions);

            Interpreter.Options options = new Interpreter.Options();
            options.addDelegate(nnApiDelegate);
            options.setNumThreads(4);

            tflite = new Interpreter(modelBuffer, options);
            _delegateLabel.postValue("NNAPI (qti-dsp)");
            Log.d(TAG, "Using NNAPI delegate (qti-dsp)");
            return true;
        } catch (Exception e) {
            Log.e(TAG, "NNAPI qti-dsp failed, trying qti-gpu: " + e.getMessage());
            if (nnApiDelegate != null) { nnApiDelegate.close(); nnApiDelegate = null; }
            tflite = null;
        }

        // ▼ DSP 실패 시 qti-gpu로 재시도
        try {
            NnApiDelegate.Options nnOptions = new NnApiDelegate.Options();
            nnOptions.setAcceleratorName("qti-gpu");
            nnOptions.setUseNnapiCpu(true);

            nnApiDelegate = new NnApiDelegate(nnOptions);

            Interpreter.Options options = new Interpreter.Options();
            options.addDelegate(nnApiDelegate);
            options.setNumThreads(4);

            tflite = new Interpreter(modelBuffer, options);
            _delegateLabel.postValue("NNAPI (qti-gpu)");
            Log.d(TAG, "Using NNAPI delegate (qti-gpu)");
            return true;
        } catch (Exception e) {
            Log.e(TAG, "NNAPI qti-gpu also failed: " + e.getMessage());
            if (nnApiDelegate != null) { nnApiDelegate.close(); nnApiDelegate = null; }
            tflite = null;
            return false;
        }
    }

    // ── GPU 초기화 시도 ──────────────────────────────────────
    private boolean tryInitGpu(MappedByteBuffer modelBuffer) {
        try {
            gpuDelegate = new GpuDelegate();
            Interpreter.Options options = new Interpreter.Options();
            options.addDelegate(gpuDelegate);
            tflite = new Interpreter(modelBuffer, options);
            _delegateLabel.postValue("GPU");
            Log.d(TAG, "Using GPU delegate");
            return true;
        } catch (Exception e) {
            Log.e(TAG, "GPU init error", e);
            if (gpuDelegate != null) { gpuDelegate.close(); gpuDelegate = null; }
            tflite = null;
            return false;
        }
    }

    // ── CPU 초기화 ───────────────────────────────────────────
    private void tryInitCpu(MappedByteBuffer modelBuffer) {
        try {
            Interpreter.Options options = new Interpreter.Options();
            options.setNumThreads(4);
            tflite = new Interpreter(modelBuffer, options);
            _delegateLabel.postValue("CPU (fallback)");
            Log.d(TAG, "Using CPU");
        } catch (Exception e) {
            Log.e(TAG, "CPU init error", e);
            tflite = null;
        }
    }

    // ── 프레임 처리 ──────────────────────────────────────────
    public void processFrame(Bitmap bitmap) {
        if (tflite == null) return;

        new Thread(() -> {
            // ▼ synchronized로 동시 접근 차단
            synchronized (tfliteLock) {
                if (tflite == null) return; // double-check

                try {
                    ByteBuffer inputBuffer = bitmapToByteBuffer(bitmap);

                    int[] outShape = tflite.getOutputTensor(0).shape();
                    int outH = outShape[1];
                    int outW = outShape[2];
                    int outC = outShape[3];

                    byte[][][][] outputBuffer = new byte[1][outH][outW][outC];

                    long startMs = System.currentTimeMillis();
                    tflite.run(inputBuffer, outputBuffer);
                    long elapsedMs = System.currentTimeMillis() - startMs;

                    _inferenceTime.postValue(elapsedMs);

                    Bitmap maskBitmap = outputToBitmap(outputBuffer, outH, outW, outC);
                    _mask.postValue(maskBitmap);

                } catch (Exception e) {
                    Log.e(TAG, "Inference error", e);
                }
            }
        }).start();
    }

    // ── Bitmap → uint8 ByteBuffer ─────────────────────────────
    private ByteBuffer bitmapToByteBuffer(Bitmap bitmap) {
        ByteBuffer buffer = ByteBuffer.allocateDirect(
                1 * INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNEL);
        buffer.order(ByteOrder.nativeOrder());

        Bitmap scaled = (bitmap.getWidth() == INPUT_WIDTH && bitmap.getHeight() == INPUT_HEIGHT)
                ? bitmap
                : Bitmap.createScaledBitmap(bitmap, INPUT_WIDTH, INPUT_HEIGHT, true);

        int[] pixels = new int[INPUT_WIDTH * INPUT_HEIGHT];
        scaled.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT);

        for (int pixel : pixels) {
            buffer.put((byte) ((pixel >> 16) & 0xFF));
            buffer.put((byte) ((pixel >>  8) & 0xFF));
            buffer.put((byte) ( pixel        & 0xFF));
        }
        buffer.rewind();
        return buffer;
    }

    // ── int8 출력 → argmax → 색상 Bitmap ─────────────────────
    private Bitmap outputToBitmap(byte[][][][] output, int h, int w, int c) {
        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int  maxClass = 0;
                byte maxVal   = output[0][y][x][0];
                for (int cls = 1; cls < c; cls++) {
                    if (output[0][y][x][cls] > maxVal) {
                        maxVal   = output[0][y][x][cls];
                        maxClass = cls;
                    }
                }
                int color = (maxClass < CLASS_COLORS.length)
                        ? CLASS_COLORS[maxClass] : Color.TRANSPARENT;
                bmp.setPixel(x, y, color);
            }
        }
        return bmp;
    }

    // ── TFLite 모델 파일 로드 ─────────────────────────────────
    private MappedByteBuffer loadModelFile(Context context, String fileName) throws IOException {
        android.content.res.AssetFileDescriptor fd =
                context.getAssets().openFd(fileName);
        FileInputStream inputStream = new FileInputStream(fd.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        return fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                fd.getStartOffset(),
                fd.getDeclaredLength());
    }

    // ── 리소스 해제 ──────────────────────────────────────────
    // releaseTflite()도 같은 lock으로 보호
    private void releaseTflite() {
        synchronized (tfliteLock) {
            if (tflite != null)        { tflite.close();       tflite = null; }
            if (nnApiDelegate != null) { nnApiDelegate.close(); nnApiDelegate = null; }
            if (gpuDelegate != null)   { gpuDelegate.close();   gpuDelegate = null; }
        }
    }

    @Override
    protected void onCleared() {
        super.onCleared();
        releaseTflite();
    }
}