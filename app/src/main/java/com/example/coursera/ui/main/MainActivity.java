package com.example.coursera.ui.main;

import android.graphics.Bitmap;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.TextureView;
import android.view.View;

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

    // UNet 입력 해상도
    private static final int UNET_WIDTH  = 128;
    private static final int UNET_HEIGHT = 96;

    private PlayerView playerView;
    private OverlayView overlayView;
    private MainViewModel viewModel;
    private ExoPlayer player;
    private Handler analysisHandler = new Handler(Looper.getMainLooper());

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        playerView  = findViewById(R.id.player_view);
        overlayView = findViewById(R.id.overlay_view);

        viewModel = new ViewModelProvider(this).get(MainViewModel.class);
        viewModel.initSegmentor(this);

        // UNet 마스크 결과 수신 → OverlayView에 전달
        viewModel.mask.observe(this, bitmap -> {
            if (bitmap != null) {
                Log.d(TAG, "Mask received: " + bitmap.getWidth() + "x" + bitmap.getHeight());
                overlayView.setMask(bitmap);
            }
        });

        setupPlayer();
        analysisHandler.post(analysisRunnable);
    }

    private void setupPlayer() {
        player = new ExoPlayer.Builder(this).build();
        playerView.setPlayer(player);

        player.addListener(new Player.Listener() {
            @Override
            public void onVideoSizeChanged(VideoSize videoSize) {
                Log.d(TAG, "Video size: " + videoSize.width + "x" + videoSize.height);
                overlayView.setVideoSize(videoSize.width, videoSize.height);
            }
        });

        androidx.media3.common.MediaItem mediaItem =
                androidx.media3.common.MediaItem.fromUri("asset:///road_video.mp4");
        player.setMediaItem(mediaItem);
        player.prepare();
        player.play();
    }

    private final Runnable analysisRunnable = new Runnable() {
        @Override
        public void run() {
            if (player != null && player.isPlaying()) {
                View videoView = playerView.getVideoSurfaceView();
                if (videoView instanceof TextureView) {
                    // UNet 입력 크기(128×96)로 직접 캡처
                    Bitmap bitmap = ((TextureView) videoView).getBitmap(UNET_WIDTH, UNET_HEIGHT);
                    if (bitmap != null) {
                        viewModel.processFrame(bitmap);
                    } else {
                        Log.e(TAG, "Bitmap is NULL!");
                    }
                } else {
                    Log.e(TAG, "Not TextureView: " +
                            (videoView != null ? videoView.getClass().getSimpleName() : "null"));
                }
            }
            analysisHandler.postDelayed(this, 100); // 10fps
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