package com.marusys.remote.courserayolo.ui.common;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

import com.marusys.remote.courserayolo.data.model.DetectionResult;

import java.util.ArrayList;
import java.util.List;

public class OverlayView extends View {
    private List<DetectionResult> results = new ArrayList<>();
    private Paint paint = new Paint();

    public OverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        paint.setColor(Color.RED);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(5.0f);
    }

    public void setResults(List<DetectionResult> results) {
        this.results = results;
        invalidate(); // 다시 그리기 요청
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        for (DetectionResult res : results) {
            canvas.drawRect(res.getLocation(), paint);
        }
    }
}