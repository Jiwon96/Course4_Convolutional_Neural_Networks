package com.marusys.remote.courserayolo.data.model;

import android.graphics.RectF;

public class DetectionResult {
    public RectF boundingBox;
    public float score;
    public int classIndex;

    public DetectionResult(RectF boundingBox, float score, int classIndex) {
        this.boundingBox = boundingBox;
        this.score = score;
        this.classIndex = classIndex;
    }
}