package com.marusys.remote.courserayolo.ui.main;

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

import com.marusys.remote.courserayolo.R;
import com.marusys.remote.courserayolo.ui.common.OverlayView;

@OptIn(markerClass = UnstableApi.class)
public class MainActivity extends FragmentActivity {

    private PlayerView playerView;
    private OverlayView overlayView;        // ★ 멤버로 선언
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
        viewModel.initDetector(this);

        viewModel.results.observe(this, results -> {
            if (results != null) {
                Log.d("YOLO_CHECK", "Detected objects: " + results.size());
                overlayView.setResults(results);
            }
        });

        setupPlayer();
        analysisHandler.post(analysisRunnable);
    }

    private void setupPlayer() {
        player = new ExoPlayer.Builder(this).build();
        playerView.setPlayer(player);

        // ★ 영상 실제 해상도를 OverlayView에 전달
        player.addListener(new Player.Listener() {
            @Override
            public void onVideoSizeChanged(VideoSize videoSize) {
                Log.d("YOLO_CHECK", "Video size: " + videoSize.width + "x" + videoSize.height);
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
                    Bitmap bitmap = ((TextureView) videoView).getBitmap(608, 608);
                    if (bitmap != null) {
                        viewModel.processVideoFrame(bitmap);
                    } else {
                        Log.e("YOLO_TEST", "Bitmap is NULL!");
                    }
                } else {
                    Log.e("YOLO_TEST", "Not TextureView: " + (videoView != null ? videoView.getClass().getSimpleName() : "null"));
                }
            }
            analysisHandler.postDelayed(this, 100);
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