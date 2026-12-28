package app.nightperch;

import android.app.assist.AssistContent;
import android.app.assist.AssistStructure;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.os.Bundle;
import android.service.voice.VoiceInteractionSession;
import android.service.voice.VoiceInteractionSessionService;
import android.view.View;

import java.io.File;
import java.io.FileOutputStream;

public class SessionService extends VoiceInteractionSessionService {
    @Override
    public VoiceInteractionSession onNewSession(Bundle args) {
        return new Session(this);
    }

    /** One call of the assistant: the panel, and what was on the screen. */
    static final class Session extends VoiceInteractionSession implements Panel.Host {
        private Panel panel;

        Session(Context c) {
            super(c);
        }

        @Override
        public View onCreateContentView() {
            panel = new Panel(getContext(), this);
            panel.reset();
            return panel;
        }

        @Override
        public void onShow(Bundle args, int flags) {
            super.onShow(args, flags);
            if (panel == null) return;
            panel.reset();
            if (new File(getContext().getFilesDir(), "auto-listen").exists()) panel.listenNow();
        }

        private boolean mayLook() {
            // the switch in the app's settings
            return new File(getContext().getFilesDir(), "see-screen").exists();
        }

        @Override
        public void onHandleAssist(AssistState state) {
            AssistStructure s = state.getAssistStructure();
            if (panel == null || s == null || !mayLook()) return;
            StringBuilder out = new StringBuilder();
            AssistContent content = state.getAssistContent();
            if (content != null && content.getWebUri() != null) out.append("Page: ").append(content.getWebUri()).append('\n');
            for (int i = 0; i < s.getWindowNodeCount(); i++) walk(s.getWindowNodeAt(i).getRootViewNode(), out, 0);
            panel.screenText(out.toString());
        }

        private static void walk(AssistStructure.ViewNode n, StringBuilder out, int depth) {
            if (n == null || depth > 50 || out.length() > 7000 || n.getVisibility() != View.VISIBLE) return;
            int type = n.getInputType() & (android.text.InputType.TYPE_MASK_CLASS | android.text.InputType.TYPE_MASK_VARIATION);
            boolean secret = type == 0x81 || type == 0x91 || type == 0xe1 || type == 0x12;
            CharSequence t = n.getText() != null && n.getText().length() > 0 ? n.getText() : n.getContentDescription();
            if (t != null && t.length() > 0 && !secret) out.append(t).append('\n');
            for (int i = 0; i < n.getChildCount(); i++) walk(n.getChildAt(i), out, depth + 1);
        }

        @Override
        public void onHandleScreenshot(Bitmap shot) {
            if (panel == null || shot == null || !mayLook()) return;
            try {
                File dir = new File(getContext().getFilesDir(), "shots");
                dir.mkdirs();
                File f = new File(dir, "screen.jpg");
                float k = Math.min(1f, 1280f / Math.max(shot.getWidth(), shot.getHeight()));
                Bitmap soft = shot.copy(Bitmap.Config.ARGB_8888, false);
                Bitmap small = Bitmap.createScaledBitmap(soft, Math.round(shot.getWidth() * k), Math.round(shot.getHeight() * k), true);
                try (FileOutputStream o = new FileOutputStream(f)) {
                    small.compress(Bitmap.CompressFormat.JPEG, 85, o);
                }
                panel.screenShot(f.getAbsolutePath());
            } catch (Exception e) {
                android.util.Log.w("Nightperch", "screenshot: " + e);
            }
        }

        @Override
        public void close() {
            hide();
        }

        @Override
        public void openApp(String conv) {
            startAssistantActivity(new Intent(getContext(), MainActivity.class).putExtra("conv", conv));
            hide();
        }

        @Override
        public void pick(String how) {
            // the panel lies over every app, the camera included, so it steps aside and comes back
            // a picker left open from last time must not come back instead of a new one
            startAssistantActivity(new Intent(getContext(), PickActivity.class).putExtra("how", how).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TASK));
            hide();
        }

        @Override
        public Runnable replace(String text) {
            return null;
        }
    }
}
