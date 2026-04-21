package com.example.coursera.ui.main;

/**
 * TFLite 모델 초기화 완료를 MainActivity에 알리는 콜백 인터페이스.
 *
 * 사용 이유:
 * - initSegmentor()는 백그라운드 스레드에서 delegate 초기화를 실행한다.
 * - 초기화 완료 시점을 MainActivity가 알아야 player.play()와
 *   analysisRunnable을 시작할 수 있다.
 * - LiveData 대신 콜백을 사용하는 이유: 초기화는 1회성 이벤트이고,
 *   완료 즉시 UI 동작(재생 시작)을 트리거해야 하기 때문.
 *
 * 사용 예시 (MainActivity):
 *   viewModel.initSegmentor(this, type, success -> {
 *       runOnUiThread(() -> {
 *           player.play();
 *           analysisHandler.post(analysisRunnable);
 *       });
 *   });
 */
public interface InitCallback {
    /**
     * 초기화 완료 시 호출된다.
     * 백그라운드 스레드에서 호출되므로 UI 작업은 runOnUiThread()로 감싸야 한다.
     *
     * @param success true: 초기화 성공 (NNAPI/GPU/CPU 중 하나라도 성공)
     *                false: 모델 파일 로드 실패 등 치명적 오류
     */
    void onComplete(boolean success);
}