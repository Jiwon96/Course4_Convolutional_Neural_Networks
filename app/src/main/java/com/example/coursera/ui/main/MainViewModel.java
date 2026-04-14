package com.example.coursera.ui.main;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Log;

import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;

public class MainViewModel extends ViewModel {

    private static final String TAG = "UNET_CHECK";

    // UNet 입력 shape: [1, 96, 128, 3]
    private static final int INPUT_HEIGHT  = 96;
    private static final int INPUT_WIDTH   = 128;
    private static final int INPUT_CHANNEL = 3;

    // 출력 클래스 수
    private static final int NUM_CLASSES = 23;

    // 클래스별 색상 팔레트 (인덱스 0 = 배경 → 투명)
    // 필요에 따라 클래스 의미에 맞게 수정하세요
    private static final int[] CLASS_COLORS = {
            0x00000000, // 0:  배경        (투명)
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

    private Interpreter tflite;
    private boolean isProcessing = false;

    // 세그멘테이션 마스크 Bitmap LiveData
    private final MutableLiveData<Bitmap> _mask = new MutableLiveData<>();
    public final LiveData<Bitmap> mask = _mask;

    // ── 초기화 ──────────────────────────────────────────────
    public void initSegmentor(Context context) {
        try {
            MappedByteBuffer modelBuffer = loadModelFile(context, "unet.tflite");
            Interpreter.Options options = new Interpreter.Options();
            options.setNumThreads(4);
            tflite = new Interpreter(modelBuffer, options);
            Log.d(TAG, "UNet model loaded successfully");

            // 입출력 shape 로그 확인
            int[] inShape  = tflite.getInputTensor(0).shape();
            int[] outShape = tflite.getOutputTensor(0).shape();
            Log.d(TAG, "Input  shape: " + Arrays.toString(inShape));
            Log.d(TAG, "Output shape: " + Arrays.toString(outShape));

        } catch (Exception e) {
            Log.e(TAG, "Failed to load UNet model", e);
        }
    }

    // ── 프레임 처리 ─────────────────────────────────────────
    public void processFrame(Bitmap bitmap) {
        if (isProcessing || tflite == null) return;
        isProcessing = true;

        new Thread(() -> {
            try {
                // 1. Bitmap → uint8 ByteBuffer
                ByteBuffer inputBuffer = bitmapToByteBuffer(bitmap);

                // 2. 출력 버퍼: int8 [1, 96, 128, 23]
                int[] outShape = tflite.getOutputTensor(0).shape();
                int outH = outShape[1]; // 96
                int outW = outShape[2]; // 128
                int outC = outShape[3]; // 23

                byte[][][][] outputBuffer = new byte[1][outH][outW][outC];

                // 3. 추론 실행
                tflite.run(inputBuffer, outputBuffer);

                // 4. argmax → 클래스 인덱스 → 색상 Bitmap
                Bitmap maskBitmap = outputToBitmap(outputBuffer, outH, outW, outC);
                _mask.postValue(maskBitmap);

            } catch (Exception e) {
                Log.e(TAG, "Inference error", e);
            } finally {
                isProcessing = false;
            }
        }).start();
    }

    // ── Bitmap → uint8 ByteBuffer ────────────────────────────
    // 입력 quantization: 0.003921568 * q  →  모델이 내부에서 /255 처리
    // 따라서 raw uint8 (0~255) 그대로 넣으면 됨
    private ByteBuffer bitmapToByteBuffer(Bitmap bitmap) {
        // uint8: 1바이트 × H × W × C
        ByteBuffer buffer = ByteBuffer.allocateDirect(
                1 * INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNEL);
        buffer.order(ByteOrder.nativeOrder());

        // 필요 시 리사이즈
        Bitmap scaled = (bitmap.getWidth() == INPUT_WIDTH && bitmap.getHeight() == INPUT_HEIGHT)
                ? bitmap
                : Bitmap.createScaledBitmap(bitmap, INPUT_WIDTH, INPUT_HEIGHT, true);

        int[] pixels = new int[INPUT_WIDTH * INPUT_HEIGHT];
        scaled.getPixels(pixels, 0, INPUT_WIDTH, 0, 0, INPUT_WIDTH, INPUT_HEIGHT);

        for (int pixel : pixels) {
            buffer.put((byte) ((pixel >> 16) & 0xFF)); // R
            buffer.put((byte) ((pixel >>  8) & 0xFF)); // G
            buffer.put((byte) ( pixel        & 0xFF)); // B
        }

        buffer.rewind();
        return buffer;
    }

    // ── int8 출력 → argmax → 색상 Bitmap ────────────────────
    private Bitmap outputToBitmap(byte[][][][] output, int h, int w, int c) {
        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {

                // argmax: int8 값이 가장 큰 클래스 선택
                // int8는 -128~127이므로 & 0xFF 없이 직접 비교
                int maxClass = 0;
                byte maxVal  = output[0][y][x][0];
                for (int cls = 1; cls < c; cls++) {
                    if (output[0][y][x][cls] > maxVal) {
                        maxVal   = output[0][y][x][cls];
                        maxClass = cls;
                    }
                }

                // 클래스 인덱스 → 팔레트 색상
                int color = (maxClass < CLASS_COLORS.length)
                        ? CLASS_COLORS[maxClass]
                        : Color.TRANSPARENT;

                bmp.setPixel(x, y, color);
            }
        }

        return bmp;
    }

    // ── TFLite 모델 파일 로드 ────────────────────────────────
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

    @Override
    protected void onCleared() {
        super.onCleared();
        if (tflite != null) {
            tflite.close();
            tflite = null;
        }
    }
}