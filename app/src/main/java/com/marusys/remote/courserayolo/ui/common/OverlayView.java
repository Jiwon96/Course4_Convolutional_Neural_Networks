package com.marusys.remote.courserayolo.ui.common;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import com.marusys.remote.courserayolo.data.model.DetectionResult;

import java.util.ArrayList;
import java.util.List;

public class OverlayView extends View {

    private List<DetectionResult> results = new ArrayList<>();

    // ★ 영상 원본 크기 (MainActivity에서 setVideoSize로 설정)
    private int videoWidth  = 0;
    private int videoHeight = 0;

    private final Paint boxPaint   = new Paint();
    private final Paint textPaint  = new Paint();
    private final Paint textBgPaint = new Paint();

    private final String[] LABELS = {
            "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
            "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
            "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
            "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
            "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
            "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
            "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake",
            "chair","couch","potted plant","bed","dining table","toilet","tv","laptop",
            "mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink",
            "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
    };

    private final int[] COLORS = {
            0xFFFF4444, 0xFF44FF44, 0xFF4444FF, 0xFFFFFF00, 0xFF00FFFF,
            0xFFFF00FF, 0xFFFF8800, 0xFF8800FF, 0xFF00FF88, 0xFFFF0088
    };

    public OverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(4f);
        boxPaint.setAntiAlias(true);

        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(34f);
        textPaint.setAntiAlias(true);
        textPaint.setStyle(Paint.Style.FILL);

        textBgPaint.setStyle(Paint.Style.FILL);
        textBgPaint.setAlpha(180);
    }

    /**
     * ★ MainActivity에서 반드시 호출: 영상 원본 해상도 설정
     * ExoPlayer의 videoSize 콜백에서 받은 값을 넘겨주세요.
     */
    public void setVideoSize(int width, int height) {
        this.videoWidth  = width;
        this.videoHeight = height;
        invalidate();
    }

    public void setResults(List<DetectionResult> results) {
        this.results = (results != null) ? results : new ArrayList<>();
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);

        float viewW = getWidth();
        float viewH = getHeight();
        if (viewW == 0 || viewH == 0 || results.isEmpty()) return;

        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        // ExoPlayer의 PlayerView는 기본적으로 영상을 letterbox/pillarbox
        // 방식으로 뷰 안에 맞춥니다. 영상이 실제로 그려지는 영역을 계산합니다.
        //
        // YoloDetector는 0~1 정규화 좌표를 저장합니다.
        // 이 좌표는 getBitmap(608,608)로 잡은 프레임 기준이므로
        // 영상 원본 비율을 기반으로 뷰 안의 실제 렌더링 영역에 매핑해야 합니다.
        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        float videoAspect;
        if (videoWidth > 0 && videoHeight > 0) {
            videoAspect = (float) videoWidth / videoHeight;
        } else {
            // 영상 크기 모를 경우 16:9 가정
            videoAspect = 16f / 9f;
        }

        float viewAspect = viewW / viewH;

        // 뷰 안에서 영상이 실제로 그려지는 영역 (letterbox/pillarbox)
        float renderW, renderH, renderX, renderY;
        if (videoAspect > viewAspect) {
            // 좌우가 꽉 참, 위아래 여백
            renderW = viewW;
            renderH = viewW / videoAspect;
            renderX = 0;
            renderY = (viewH - renderH) / 2f;
        } else {
            // 위아래 꽉 참, 좌우 여백
            renderH = viewH;
            renderW = viewH * videoAspect;
            renderX = (viewW - renderW) / 2f;
            renderY = 0;
        }

        for (DetectionResult res : results) {
            if (res.boundingBox == null) continue;

            // YoloDetector가 준 0~1 정규화 좌표 → 뷰 내 실제 영상 영역 좌표로 변환
            float left   = renderX + res.boundingBox.left   * renderW;
            float top    = renderY + res.boundingBox.top    * renderH;
            float right  = renderX + res.boundingBox.right  * renderW;
            float bottom = renderY + res.boundingBox.bottom * renderH;

            int color = COLORS[Math.abs(res.classIndex) % COLORS.length];
            boxPaint.setColor(color);
            textBgPaint.setColor(color);

            canvas.drawRect(left, top, right, bottom, boxPaint);

            if (res.classIndex >= 0 && res.classIndex < LABELS.length) {
                String label = LABELS[res.classIndex] + " " + String.format("%.0f%%", res.score * 100);
                float tw = textPaint.measureText(label);
                float th = textPaint.getTextSize();

                float labelTop = (top - th - 6 >= 0) ? top - th - 6 : bottom;
                canvas.drawRect(left, labelTop, left + tw + 8, labelTop + th + 4, textBgPaint);
                canvas.drawText(label, left + 4, labelTop + th, textPaint);
            }
        }
    }
}