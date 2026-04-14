package com.example.coursera.ui.common;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

/**
 * 세그멘테이션 마스크를 영상 위에 오버레이하는 View.
 * activity_main.xml 에서 PlayerView 바로 위에 겹쳐 배치하세요.
 *
 * 예시 레이아웃:
 *   <FrameLayout ...>
 *       <androidx.media3.ui.PlayerView android:id="@+id/player_view" ... />
 *       <com.example.coursera.ui.main.OverlayView android:id="@+id/overlay_view"
 *           android:layout_width="match_parent"
 *           android:layout_height="match_parent" />
 *   </FrameLayout>
 */
public class OverlayView extends View {

    private Bitmap maskBitmap = null;
    private int videoWidth    = 0;
    private int videoHeight   = 0;
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);

    public OverlayView(Context context) {
        super(context);
    }

    public OverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
    }

    public OverlayView(Context context, AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
    }

    /** MainViewModel의 mask LiveData에서 호출 */
    public void setMask(Bitmap mask) {
        this.maskBitmap = mask;
        postInvalidate(); // 백그라운드 스레드에서도 안전하게 재그리기 요청
    }

    /** 영상 실제 해상도 설정 - Player.Listener.onVideoSizeChanged() 에서 호출 */
    public void setVideoSize(int width, int height) {
        this.videoWidth  = width;
        this.videoHeight = height;
        postInvalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (maskBitmap == null) return;

        int viewW = getWidth();
        int viewH = getHeight();

        // 영상이 PlayerView 안에서 letterbox 되는 실제 영역 계산
        float videoAspect = (videoWidth > 0 && videoHeight > 0)
                ? (float) videoWidth / videoHeight
                : (float) maskBitmap.getWidth() / maskBitmap.getHeight();

        float viewAspect = (float) viewW / viewH;

        float drawW, drawH, offsetX, offsetY;
        if (videoAspect > viewAspect) {
            // 가로가 꽉 참 → 위아래 레터박스
            drawW   = viewW;
            drawH   = viewW / videoAspect;
            offsetX = 0;
            offsetY = (viewH - drawH) / 2f;
        } else {
            // 세로가 꽉 참 → 좌우 레터박스
            drawH   = viewH;
            drawW   = viewH * videoAspect;
            offsetX = (viewW - drawW) / 2f;
            offsetY = 0;
        }

        // 마스크(96×128)를 영상 영역 크기로 스케일해서 정확히 겹치게 그리기
        Matrix matrix = new Matrix();
        matrix.postScale(drawW / maskBitmap.getWidth(), drawH / maskBitmap.getHeight());
        matrix.postTranslate(offsetX, offsetY);

        canvas.drawBitmap(maskBitmap, matrix, paint);
    }
}