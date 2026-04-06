package com.marusys.remote.courserayolo.ui.main;

import android.os.Bundle;
import android.util.Log;

import androidx.fragment.app.FragmentActivity;

import com.marusys.remote.courserayolo.R;

public class MainActivity extends FragmentActivity {
    private static final String TAG = "MainActivity";
    private ExoPlayer player;
    private MainViewModel viewModel;
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        viewModel = new ViewModelProvider(this).get(MainViewModel.class);
        OverlayView overlayView = findViewById(R.id.overlay_view);

        // 2. ExoPlayer 설정
        player = new ExoPlayer.Builder(this).build();
        PlayerView playerView = findViewById(R.id.player_view);
        playerView.setPlayer(player);
        
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        Log.i(TAG, "리소스 해제 완료");
    }
}
