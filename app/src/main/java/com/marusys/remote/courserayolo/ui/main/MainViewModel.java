package com.marusys.remote.courserayolo.ui.main;

import android.graphics.Bitmap;

import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;
import androidx.lifecycle.ViewModel;

import com.marusys.remote.courserayolo.data.model.DetectionResult;
import com.marusys.remote.courserayolo.domain.detector.YoloDetector;

import java.util.List;

public class MainViewModel extends ViewModel {
    // 분석 결과를 담는 통 (Activity가 관찰함)
    private MutableLiveData<List<DetectionResult>> _results = new MutableLiveData<>();
    public LiveData<List<DetectionResult>> results = _results;
    private YoloDetector detector;

    // 비디오 프레임이 들어오면 분석 요청 (Activity는 이걸 호출만 함)
    public void analyzeFrame(Bitmap bitmap) {
        // 별도 스레드에서 분석 수행
        List<DetectionResult> found = detector.detect(bitmap);
        _results.postValue(found); // UI 스레드에 알림
    }

}
