package app.nightperch;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import android.os.SystemClock;

/**
 * The dim and the slow color wash behind the panel, in the manner of Circle to Search: soft lights
 * resting around the edges, drifting faster while it listens and faster still while it thinks.
 */
final class Glow {
    static final int IDLE = 0, LISTENING = 1, THINKING = 2, SPEAKING = 3;

    // color, then where it rests as parts of the width and height, how far it drifts, and its offset
    private static final int[] COLORS = {0xFF4285F4, 0xFFEA4335, 0xFFFBBC04, 0xFF34A853, 0xFF4285F4};
    private static final float[][] REST = {
            {0f, .05f, .10f, 0f}, {1f, .12f, .10f, 1.3f}, {1.05f, .62f, .12f, 2.6f},
            {.35f, 1.02f, .14f, 3.9f}, {-.05f, .58f, .10f, 5.2f}};

    private final Paint[] paints = new Paint[COLORS.length];
    private final Matrix at = new Matrix();
    private int state = IDLE;
    private float strength = 0f, speed = 1f;
    private double clock = 0;
    private long last = 0;
    /** How loud the person is, or how fresh the last spoken word; and that, smoothed. */
    private float heard = 0f, loud = 0f;

    Glow() {
        for (int i = 0; i < paints.length; i++) {
            int c = COLORS[i];
            paints[i] = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.DITHER_FLAG);
            paints[i].setShader(new RadialGradient(0, 0, 1,
                    new int[]{c, (c & 0x00FFFFFF) | (110 << 24), c & 0x00FFFFFF},
                    new float[]{0f, .45f, 1f}, Shader.TileMode.CLAMP));
        }
    }

    void state(int s) {
        state = s;
    }

    /** The person's voice, 0 to 1. */
    void level(float v) {
        heard = v;
    }

    /** A word is being read out. */
    void pulse() {
        heard = .8f;
    }

    /** Fade in again, for a new call. */
    void restart() {
        strength = 0f;
        last = 0;
    }

    void draw(Canvas canvas, int w, int h) {
        long now = SystemClock.uptimeMillis();
        float dt = last == 0 ? 0f : Math.min(100, now - last) / 1000f;
        last = now;
        float ease = Math.min(1f, dt / .3f);
        float target = 0f;
        if (state == LISTENING) {
            target = heard;
        } else if (state == SPEAKING) {
            // a soft murmur under the words, for voices that don't say where they are
            target = Math.max(heard, .25f + .2f * (float) (Math.sin(now / 170.0) * Math.sin(now / 410.0)));
            heard *= Math.max(0f, 1f - dt * 6f);
        }
        // quick to rise, slower to settle
        loud += (target - loud) * Math.min(1f, dt / (target > loud ? .07f : .25f));
        float wanted = state == LISTENING ? .9f + .35f * loud : state == SPEAKING ? .85f + .35f * loud : state == THINKING ? .9f : .8f;
        float pace = state == LISTENING ? 1.5f + 2f * loud : state == SPEAKING ? 1.6f + 1.5f * loud : state == THINKING ? 3.6f : 1f;
        strength += (wanted - strength) * ease;
        speed += (pace - speed) * ease;
        clock += dt * speed;
        float breath = state == LISTENING ? .88f + .12f * (float) Math.sin(now / 1800.0 * 2 * Math.PI) : 1f;

        canvas.drawColor(Color.argb(Math.round(90 * Math.min(1f, strength / .8f)), 0, 0, 0));
        double phase = clock * 2 * Math.PI / 9;
        float radius = (.95f + .12f * loud) * Math.min(w, h);
        for (int i = 0; i < paints.length; i++) {
            float[] r = REST[i];
            float x = r[0] * w + (float) Math.cos(phase + r[3]) * r[2] * w;
            float y = r[1] * h + (float) Math.sin(.8 * phase + r[3]) * r[2] * w;
            at.setScale(radius, radius);
            at.postTranslate(x, y);
            paints[i].getShader().setLocalMatrix(at);
            paints[i].setAlpha(Math.round(255 * .62f * strength * breath));
            canvas.drawCircle(x, y, radius, paints[i]);
        }
    }
}
