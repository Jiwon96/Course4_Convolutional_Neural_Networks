package com.marusys.remote.courserayolo.ui.main;

import android.content.Context;
import android.graphics.Bitmap;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;
import com.marusys.remote.courserayolo.data.model.DetectionResult;
import com.marusys.remote.courserayolo.domain.detector.YoloDetector;
import java.util.List;

public class MainViewModel extends ViewModel {
    private final MutableLiveData<List<DetectionResult>> _results = new MutableLiveData<>();
    public LiveData<List<DetectionResult>> results = _results;

    private YoloDetector detector;
    private boolean isProcessing = false; // 분석 중복 방지 플래그

    public void initDetector(Context context) {
        try {
            // assets에 있는 정확한 파일명 확인 필수
            detector = new YoloDetector(context, "yolo_int8.tflite");
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    // MainActivity에서 호출하는 메서드명
    public void processVideoFrame(Bitmap bitmap) {
        if (isProcessing || detector == null) return;

        isProcessing = true;
        new Thread(() -> {
            try {
                List<DetectionResult> found = detector.detect(bitmap);
                _results.postValue(found);
            } finally {
                isProcessing = false;
            }
        }).start();
    }
}