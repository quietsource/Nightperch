package app.nightperch;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Bundle;

/** The panel as a see-through window: for selected text, voice mode, the tile and the widget. */
public class PanelActivity extends Activity implements Panel.Host {
    private Panel panel;
    private boolean editable;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().setDecorFitsSystemWindows(false);
        panel = new Panel(this, this);
        panel.useScreen = false;
        setContentView(panel);
        panel.reset();
        String image = getIntent().getStringExtra("image");
        // only a picture Nightperch put away itself: this window can be opened by other apps
        if (image != null && image.startsWith(getFilesDir().getAbsolutePath() + "/shots/") && !image.contains("..")) panel.attach(image);
        CharSequence picked = getIntent().getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT);
        if (picked != null) {
            editable = !getIntent().getBooleanExtra(Intent.EXTRA_PROCESS_TEXT_READONLY, false);
            panel.selection(picked.toString());
        } else if (getIntent().getBooleanExtra("live", false) || Intent.ACTION_VOICE_COMMAND.equals(getIntent().getAction())) {
            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) panel.live();
            else requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] p, int[] granted) {
        if (granted.length > 0 && granted[0] == PackageManager.PERMISSION_GRANTED) panel.live();
    }

    @Override
    public void close() {
        finish();
    }

    @Override
    public void openApp(String conv) {
        startActivity(new Intent(this, MainActivity.class).putExtra("conv", conv).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        finish();
    }

    @Override
    public void pick(String how) {
        startActivity(new Intent(this, PickActivity.class).putExtra("how", how));
        finish();
    }

    @Override
    public Runnable replace(String text) {
        if (!editable) return null;
        return () -> {
            setResult(RESULT_OK, new Intent().putExtra(Intent.EXTRA_PROCESS_TEXT, text));
            finish();
        };
    }
}
