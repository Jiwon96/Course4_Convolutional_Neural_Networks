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

@OptIn(markerClass = UnstableApi.class)
public class MainActivity extends FragmentActivity {

    private static final String TAG = "UNET_CHECK";

    private static final int UNET_WIDTH  = 128;
    private static final int UNET_HEIGHT = 96;

    private PlayerView playerView;
    private OverlayView overlayView;
    private TextView tvInferenceTime;
    private MainViewModel viewModel;
    private ExoPlayer player;
    private final Handler analysisHandler = new Handler(Looper.getMainLooper());

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        playerView       = findViewById(R.id.player_view);
        overlayView      = findViewById(R.id.overlay_view);
        tvInferenceTime  = findViewById(R.id.tv_inference_time);

        viewModel = new ViewModelProvider(this).get(MainViewModel.class);

        // 마스크 수신
        viewModel.mask.observe(this, bitmap -> {
            if (bitmap != null) {
                overlayView.setMask(bitmap);
            }
        });

        // 추론 시간 + delegate 이름 표시
        viewModel.inferenceTime.observe(this, ms -> {
            String label = viewModel.delegateLabel.getValue();
            tvInferenceTime.setText(ms + " ms  [" + (label != null ? label : "?") + "]");
        });

        viewModel.delegateLabel.observe(this, label -> {
            Long ms = viewModel.inferenceTime.getValue();
            tvInferenceTime.setText((ms != null ? ms : "--") + " ms  [" + label + "]");
        });

        setupPlayer();
        showDelegateDialog(); // ← 여기서만 한 번 호출
    }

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
                    viewModel.initSegmentor(this, type, success -> {
                        runOnUiThread(() -> {
                            player.play();
                            analysisHandler.post(analysisRunnable);
                        });
                    });
                })
                .setCancelable(false)
                .show();
    }

    private void setupPlayer() {
        player = new ExoPlayer.Builder(this).build();
        playerView.setPlayer(player);

        player.addListener(new Player.Listener() {
            @Override
            public void onVideoSizeChanged(VideoSize videoSize) {
                overlayView.setVideoSize(videoSize.width, videoSize.height);
            }
        });

        androidx.media3.common.MediaItem mediaItem =
                androidx.media3.common.MediaItem.fromUri("asset:///road_video.mp4");
        player.setMediaItem(mediaItem);
        player.prepare();
        // play()는 delegate 선택 후 호출
    }

    private final Runnable analysisRunnable = new Runnable() {
        @Override
        public void run() {
            if (player != null && player.isPlaying()) {
                View videoView = playerView.getVideoSurfaceView();
                if (videoView instanceof TextureView) {
                    Bitmap bitmap = ((TextureView) videoView).getBitmap(UNET_WIDTH, UNET_HEIGHT);
                    if (bitmap != null) {
                        viewModel.processFrame(bitmap);
                    }
                }
            }
            analysisHandler.postDelayed(this, 150);
        }
    };

    @Override
    protected void onDestroy() {
        super.onDestroy();
        analysisHandler.removeCallbacks(analysisRunnable);
        if (player != null) {
            player.release();
            player = null;
        }
    }
}