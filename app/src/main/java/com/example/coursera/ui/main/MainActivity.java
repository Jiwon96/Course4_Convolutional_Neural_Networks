package com.example.coursera.ui.main;

import android.graphics.Bitmap;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.TextureView;
import android.view.View;
import android.widget.TextView;

import androidx.annotation.OptIn;
import androidx.fragment.app.FragmentActivity;
import androidx.lifecycle.ViewModelProvider;
import androidx.media3.common.Player;
import androidx.media3.common.VideoSize;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.exoplayer.ExoPlayer;
import androidx.media3.ui.PlayerView;

import com.example.coursera.R;
import com.example.coursera.ui.common.OverlayView;

/**
 * 앱의 메인 화면 Activity.
 *
 * 역할:
 *  1. ExoPlayer로 영상(road_video.mp4) 재생
 *  2. 시작 시 delegate 선택 다이얼로그 표시 (NNAPI / GPU / CPU)
 *  3. delegate 선택 완료 후 영상 재생 시작 + 프레임 분석 루프 시작
 *  4. MainViewModel의 추론 결과(마스크, 추론시간)를 UI에 반영
 */
@OptIn(markerClass = UnstableApi.class)
public class MainActivity extends FragmentActivity {

    private static final String TAG = "UNET_CHECK";

    // UNet 모델 입력 해상도 (MainViewModel의 상수와 일치해야 함)
    private static final int UNET_WIDTH  = 128;
    private static final int UNET_HEIGHT = 96;

    private PlayerView    playerView;      // 영상 재생 View
    private OverlayView   overlayView;     // 세그멘테이션 마스크 오버레이 View
    private TextView      tvInferenceTime; // 추론 시간 + delegate 이름 표시 TextView
    private MainViewModel viewModel;       // 추론 로직 담당 ViewModel
    private ExoPlayer     player;          // 영상 재생 플레이어

    // 메인 스레드에서 주기적으로 프레임을 캡처하기 위한 Handler
    private final Handler analysisHandler = new Handler(Looper.getMainLooper());

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // View 참조 획득
        playerView      = findViewById(R.id.player_view);
        overlayView     = findViewById(R.id.overlay_view);
        tvInferenceTime = findViewById(R.id.tv_inference_time);

        // ViewModel 획득 (Activity 재생성 시에도 동일 인스턴스 반환)
        viewModel = new ViewModelProvider(this).get(MainViewModel.class);

        // 세그멘테이션 마스크 결과 수신 → OverlayView에 전달
        // mask LiveData가 갱신될 때마다 호출됨 (약 150ms 간격)
        viewModel.mask.observe(this, bitmap -> {
            if (bitmap != null) {
                overlayView.setMask(bitmap); // OverlayView에 마스크 설정 → 화면 갱신
            }
        });

        // 추론 시간 갱신 시 TextView 업데이트
        // delegateLabel의 현재값을 함께 표시 (예: "34 ms  [NNAPI]")
        viewModel.inferenceTime.observe(this, ms -> {
            String label = viewModel.delegateLabel.getValue();
            tvInferenceTime.setText(ms + " ms  [" + (label != null ? label : "?") + "]");
        });

        // delegate 변경 시(초기화 완료/폴백)에도 TextView 즉시 갱신
        // 추론 시간이 아직 없을 경우 "--"로 표시
        viewModel.delegateLabel.observe(this, label -> {
            Long ms = viewModel.inferenceTime.getValue();
            tvInferenceTime.setText((ms != null ? ms : "--") + " ms  [" + label + "]");
        });

        // 플레이어 준비 (재생은 delegate 선택 후 시작)
        setupPlayer();

        // delegate 선택 다이얼로그 표시
        // 선택 완료 후 player.play() + 분석 루프 시작
        showDelegateDialog();
    }

    /**
     * delegate 선택 다이얼로그를 표시한다.
     *
     * - setCancelable(false): 반드시 선택해야 진행 가능 (백버튼으로 닫기 불가)
     * - 선택 후 ViewModel 초기화 → 완료 콜백에서 영상 재생 + 분석 시작
     * - NNAPI/GPU 초기화 실패 시 ViewModel 내부에서 CPU로 자동 폴백됨
     */
    private void showDelegateDialog() {
        String[] options = {"NNAPI", "GPU", "CPU"};
        new android.app.AlertDialog.Builder(this)
                .setTitle("Delegate 선택")
                .setItems(options, (dialog, which) -> {
                    MainViewModel.DelegateType type;
                    if (which == 0) {
                        type = MainViewModel.DelegateType.NNAPI;
                    } else if (which == 1) {
                        type = MainViewModel.DelegateType.GPU;
                    } else {
                        type = MainViewModel.DelegateType.CPU;
                    }

                    // ViewModel에서 백그라운드 초기화 → 완료 시 콜백 호출
                    viewModel.initSegmentor(this, type, success -> {
                        // 콜백은 백그라운드 스레드에서 호출되므로 UI 작업은 runOnUiThread 필요
                        runOnUiThread(() -> {
                            player.play();                      // 영상 재생 시작
                            analysisHandler.post(analysisRunnable); // 프레임 분석 루프 시작
                        });
                    });
                })
                .setCancelable(false)
                .show();
    }

    /**
     * ExoPlayer를 초기화하고 영상 파일을 준비한다.
     *
     * prepare()까지만 호출하고 play()는 delegate 선택 완료 후 호출.
     * → 선택 전에 영상이 재생되는 것을 방지.
     *
     * onVideoSizeChanged(): 영상의 실제 해상도를 OverlayView에 전달.
     * → OverlayView에서 letterbox 영역을 계산해 마스크를 정확히 오버레이함.
     */
    private void setupPlayer() {
        player = new ExoPlayer.Builder(this).build();
        playerView.setPlayer(player);

        player.addListener(new Player.Listener() {
            @Override
            public void onVideoSizeChanged(VideoSize videoSize) {
                // 영상 실제 해상도를 OverlayView에 전달
                // OverlayView는 이 값으로 letterbox offset을 계산함
                overlayView.setVideoSize(videoSize.width, videoSize.height);
            }
        });

        // assets/road_video.mp4 로드
        androidx.media3.common.MediaItem mediaItem =
                androidx.media3.common.MediaItem.fromUri("asset:///road_video.mp4");
        player.setMediaItem(mediaItem);
        player.prepare(); // 버퍼링 시작 (재생은 아직 안 함)
    }

    /**
     * 주기적으로 영상 프레임을 캡처해 ViewModel에 추론 요청을 보내는 루프.
     *
     * Handler.postDelayed()로 150ms마다 반복 실행됨.
     * 150ms ≈ 약 6.7fps (추론 시간 ~100ms + 여유 50ms).
     *
     * TextureView.getBitmap(w, h):
     * - ExoPlayer가 TextureView 렌더링 모드일 때만 사용 가능
     * - SurfaceView 모드에서는 null 반환 → 로그로 확인 가능
     * - UNET_WIDTH×UNET_HEIGHT(128×96)로 직접 캡처해 리사이즈 비용 절감
     */
    private final Runnable analysisRunnable = new Runnable() {
        @Override
        public void run() {
            if (player != null && player.isPlaying()) {
                View videoView = playerView.getVideoSurfaceView();

                // ExoPlayer가 TextureView를 사용 중인지 확인
                if (videoView instanceof TextureView) {
                    // 모델 입력 크기(128×96)로 직접 캡처 → 별도 리사이즈 불필요
                    Bitmap bitmap = ((TextureView) videoView).getBitmap(UNET_WIDTH, UNET_HEIGHT);
                    if (bitmap != null) {
                        // ViewModel에 추론 요청 (내부에서 새 스레드로 처리)
                        viewModel.processFrame(bitmap);
                    }
                }
            }
            // 150ms 후 다시 실행 (추론이 완료되지 않아도 다음 프레임 캡처 시도)
            analysisHandler.postDelayed(this, 150);
        }
    };

    /**
     * Activity 종료 시 리소스 해제.
     *
     * - analysisHandler의 pending callback 제거: 메모리 누수 방지
     * - ExoPlayer 해제: 미디어 리소스 및 Surface 반환
     * ViewModel의 TFLite 리소스는 onCleared()에서 자동 해제됨.
     */
    @Override
    protected void onDestroy() {
        super.onDestroy();
        // 대기 중인 analysisRunnable 모두 취소
        analysisHandler.removeCallbacks(analysisRunnable);
        if (player != null) {
            player.release();
            player = null;
        }
    }
}