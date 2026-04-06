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

public class YoloDetector {
    private static final String TAG = "YOLO_TIMING";

    // ── Delegate 선택 ──────────────────────────────────────────────
    // NONE  : CPU만 사용
    // GPU   : GPU delegate
    // NNAPI : NNAPI delegate (NPU/DSP 포함)
    public enum DelegateMode { NONE, GPU, NNAPI }

    private static final DelegateMode ACTIVE_DELEGATE = DelegateMode.NNAPI; // ★ 여기서 변경

    // ── 모델 파라미터 ───────────────────────────────────────────────
    private final int INPUT_SIZE       = 608;
    private final int GRID_SIZE        = 19;
    private final int ANCHORS_PER_GRID = 5;
    private final int NUM_CLASSES      = 80;
    private final int VALUES_PER_ANCHOR = 5 + NUM_CLASSES; // 85

    private final float[][] ANCHORS = {
            {0.57273f, 0.67738f}, {1.87446f, 2.06253f}, {3.33843f, 5.47434f},
            {7.88282f, 3.52778f}, {9.77052f, 9.16828f}
    };

    private static final float CONF_THRESHOLD = 0.4f;
    private static final float NMS_THRESHOLD  = 0.4f;
    private static final int   MAX_DETECTIONS = 15;

    // ── 내부 상태 ───────────────────────────────────────────────────
    private final Interpreter tflite;
    private GpuDelegate  gpuDelegate;
    private NnApiDelegate nnApiDelegate;

    private float OUTPUT_SCALE;
    private int   OUTPUT_ZERO_POINT;

    // 추론 시간 통계 (로그 주기 조절용)
    private long   totalInferenceMs = 0;
    private long   totalPreMs       = 0;
    private long   totalPostMs      = 0;
    private int    frameCount       = 0;
    private static final int LOG_INTERVAL = 30; // 30프레임마다 평균 출력

    private boolean diagDone = false;

    // ── 생성자 ──────────────────────────────────────────────────────
    public YoloDetector(Context context, String modelPath) throws IOException {
        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(4);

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
                nnOptions.setAllowFp16(true);               // FP16 허용으로 속도 향상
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

        tflite = new Interpreter(FileUtil.loadMappedFile(context, modelPath), options);

        OUTPUT_SCALE      = tflite.getOutputTensor(0).quantizationParams().getScale();
        OUTPUT_ZERO_POINT = tflite.getOutputTensor(0).quantizationParams().getZeroPoint();

        Log.i(TAG, "Delegate mode   = " + ACTIVE_DELEGATE);
        Log.i(TAG, "Output dtype    = " + tflite.getOutputTensor(0).dataType());
        Log.i(TAG, "Output scale    = " + OUTPUT_SCALE);
        Log.i(TAG, "Output zeroPoint= " + OUTPUT_ZERO_POINT);
    }

    // ── 추론 진입점 ─────────────────────────────────────────────────
    public List<DetectionResult> detect(Bitmap bitmap) {
        int srcW = bitmap.getWidth();
        int srcH = bitmap.getHeight();

        // 1. 전처리 시간 측정
        long t0 = System.currentTimeMillis();
        ByteBuffer inputBuffer = preprocessLetterbox(bitmap);
        long t1 = System.currentTimeMillis();

        // 2. 추론 시간 측정
        ByteBuffer outputBuffer = ByteBuffer.allocateDirect(
                GRID_SIZE * GRID_SIZE * ANCHORS_PER_GRID * VALUES_PER_ANCHOR);
        outputBuffer.order(ByteOrder.nativeOrder());
        tflite.run(inputBuffer, outputBuffer);
        long t2 = System.currentTimeMillis();

        // 3. 진단 (첫 프레임)
        if (!diagDone) {
            diagDone = true;
            printDiagnostics(outputBuffer);
        }

        // 4. 후처리 시간 측정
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

    // ── 전처리 (Letterbox) ──────────────────────────────────────────
    private ByteBuffer preprocessLetterbox(Bitmap bitmap) {
        int srcW = bitmap.getWidth();
        int srcH = bitmap.getHeight();
        float scale = Math.min((float) INPUT_SIZE / srcW, (float) INPUT_SIZE / srcH);
        int nw = (int) (srcW * scale);
        int nh = (int) (srcH * scale);
        int ox = (INPUT_SIZE - nw) / 2;
        int oy = (INPUT_SIZE - nh) / 2;

        Bitmap resized = Bitmap.createScaledBitmap(bitmap, nw, nh, true);
        int[] pixels = new int[nw * nh];
        resized.getPixels(pixels, 0, nw, 0, 0, nw, nh);
        resized.recycle();

        // 입력: uint8
        ByteBuffer buffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3);
        buffer.order(ByteOrder.nativeOrder());
        buffer.rewind();

        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                int px = x - ox, py = y - oy;
                if (px >= 0 && px < nw && py >= 0 && py < nh) {
                    int pixel = pixels[py * nw + px];
                    buffer.put((byte) ((pixel >> 16) & 0xFF));
                    buffer.put((byte) ((pixel >> 8)  & 0xFF));
                    buffer.put((byte) ( pixel        & 0xFF));
                } else {
                    buffer.put((byte) 128);
                    buffer.put((byte) 128);
                    buffer.put((byte) 128);
                }
            }
        }
        return buffer;
    }

    // ── 후처리 ──────────────────────────────────────────────────────
    private List<DetectionResult> postProcess(ByteBuffer buffer, int srcW, int srcH) {
        List<DetectionResult> allBoxes = new ArrayList<>();
        buffer.rewind();

        float scale    = Math.min((float) INPUT_SIZE / srcW, (float) INPUT_SIZE / srcH);
        float ox       = (INPUT_SIZE - srcW * scale) / 2.0f;
        float oy       = (INPUT_SIZE - srcH * scale) / 2.0f;
        float cellSize = (float) INPUT_SIZE / GRID_SIZE;

        for (int row = 0; row < GRID_SIZE; row++) {
            for (int col = 0; col < GRID_SIZE; col++) {
                int cellBase = (row * GRID_SIZE + col) * (ANCHORS_PER_GRID * VALUES_PER_ANCHOR);

                for (int a = 0; a < ANCHORS_PER_GRID; a++) {
                    int base = cellBase + a * VALUES_PER_ANCHOR;

                    // 출력: int8 → signed 그대로 읽기
                    float objConf = sigmoid(dequantize(buffer.get(base + 4)));
                    if (objConf < 0.3f) continue;

                    float tx = dequantize(buffer.get(base));
                    float ty = dequantize(buffer.get(base + 1));
                    float tw = dequantize(buffer.get(base + 2));
                    float th = dequantize(buffer.get(base + 3));

                    float maxClassConf = 0;
                    int classIdx = -1;
                    for (int c = 0; c < NUM_CLASSES; c++) {
                        float clConf = sigmoid(dequantize(buffer.get(base + 5 + c)));
                        if (clConf > maxClassConf) {
                            maxClassConf = clConf;
                            classIdx = c;
                        }
                    }

                    float score = objConf * maxClassConf;
                    if (score < CONF_THRESHOLD) continue;

                    float bx = (sigmoid(tx) + col) * cellSize;
                    float by = (sigmoid(ty) + row) * cellSize;
                    float bw = (float)(ANCHORS[a][0] * Math.exp(tw)) * cellSize;
                    float bh = (float)(ANCHORS[a][1] * Math.exp(th)) * cellSize;

                    float x1 = Math.max(0f, Math.min((bx - bw/2f - ox) / scale, srcW));
                    float y1 = Math.max(0f, Math.min((by - bh/2f - oy) / scale, srcH));
                    float x2 = Math.max(0f, Math.min((bx + bw/2f - ox) / scale, srcW));
                    float y2 = Math.max(0f, Math.min((by + bh/2f - oy) / scale, srcH));

                    if (x2 <= x1 || y2 <= y1) continue;

                    allBoxes.add(new DetectionResult(
                            new RectF(x1/srcW, y1/srcH, x2/srcW, y2/srcH),
                            score, classIdx));
                }
            }
        }

        return runPerClassNMS(allBoxes);
    }

    // ── 진단 로그 ───────────────────────────────────────────────────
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

    // ── 유틸 ────────────────────────────────────────────────────────
    // 출력 int8 signed 읽기
    private float dequantize(byte v) {
        return (v - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
    }

    private float sigmoid(float x) {
        return (float)(1.0 / (1.0 + Math.exp(-x)));
    }

    private String f(float v) { return String.format("%.4f", v); }

    private List<DetectionResult> runPerClassNMS(List<DetectionResult> results) {
        Map<Integer, List<DetectionResult>> byClass = new HashMap<>();
        for (DetectionResult r : results) {
            if (!byClass.containsKey(r.classIndex))
                byClass.put(r.classIndex, new ArrayList<>());
            byClass.get(r.classIndex).add(r);
        }
        List<DetectionResult> out = new ArrayList<>();
        for (List<DetectionResult> cls : byClass.values())
            out.addAll(runNMS(cls));
        Collections.sort(out, (a, b) -> Float.compare(b.score, a.score));
        return out.size() > MAX_DETECTIONS ? new ArrayList<>(out.subList(0, MAX_DETECTIONS)) : out;
    }

    private List<DetectionResult> runNMS(List<DetectionResult> results) {
        Collections.sort(results, (a, b) -> Float.compare(b.score, a.score));
        boolean[] sup = new boolean[results.size()];
        List<DetectionResult> out = new ArrayList<>();
        for (int i = 0; i < results.size(); i++) {
            if (sup[i]) continue;
            out.add(results.get(i));
            for (int j = i+1; j < results.size(); j++)
                if (!sup[j] && iou(results.get(i).boundingBox, results.get(j).boundingBox) > NMS_THRESHOLD)
                    sup[j] = true;
        }
        return out;
    }

    private float iou(RectF a, RectF b) {
        float iL = Math.max(a.left, b.left),  iT = Math.max(a.top, b.top);
        float iR = Math.min(a.right, b.right), iB = Math.min(a.bottom, b.bottom);
        if (iR <= iL || iB <= iT) return 0f;
        float inter = (iR-iL)*(iB-iT);
        return inter / ((a.right-a.left)*(a.bottom-a.top) + (b.right-b.left)*(b.bottom-b.top) - inter);
    }

    // ── 리소스 해제 ─────────────────────────────────────────────────
    public void close() {
        tflite.close();
        if (gpuDelegate  != null) gpuDelegate.close();
        if (nnApiDelegate != null) nnApiDelegate.close();
    }
}