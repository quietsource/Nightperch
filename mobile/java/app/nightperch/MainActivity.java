package app.nightperch;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;

import java.io.File;
import java.util.ArrayList;

import io.github.santuzius.icedandroid.IcedActivity;

/** The full app. Its screens are drawn by Rust; this handles what only an activity can. */
public class MainActivity extends IcedActivity {
    private static final int PHOTO = 1, PICTURE = 2;
    private File photo;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        Bridge.activity = this;
        if (saved == null) take(getIntent());
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                && android.os.Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, 2);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        Bridge.activity = this;
    }

    @Override
    protected void onStart() {
        super.onStart();
        Bridge.visible = true;
    }

    @Override
    protected void onStop() {
        Bridge.visible = false;
        // nothing should be heard, and sent, once the app is put away
        Voice.stopListening();
        Bridge.send("type", "listening", "on", false);
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        if (Bridge.activity == this) Bridge.activity = null;
        super.onDestroy();
    }

    @Override
    protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        take(i);
    }

    /** A notification, a link from the panel, or something shared to us. */
    private void take(Intent i) {
        if (i == null) return;
        if (Intent.ACTION_VIEW.equals(i.getAction()) && i.getData() != null && "nightperch".equals(i.getData().getScheme())) {
            Bridge.send("type", "pair", "link", i.getData().toString());
            return;
        }
        String conv = i.getStringExtra("conv");
        if (conv != null && !conv.isEmpty()) Bridge.send("type", "open", "conv", conv);
        boolean one = Intent.ACTION_SEND.equals(i.getAction());
        if (!one && !Intent.ACTION_SEND_MULTIPLE.equals(i.getAction())) return;
        ArrayList<Uri> uris = new ArrayList<>();
        if (one) {
            Uri u = i.getParcelableExtra(Intent.EXTRA_STREAM);
            if (u != null) uris.add(u);
        } else {
            ArrayList<Uri> all = i.getParcelableArrayListExtra(Intent.EXTRA_STREAM);
            if (all != null) uris.addAll(all);
        }
        CharSequence text = i.getCharSequenceExtra(Intent.EXTRA_TEXT);
        if (text != null) Bridge.send("type", "share", "text", text.toString());
        for (Uri u : uris) {
            // another app may not make us read our own private files back to it
            if (u.getAuthority() != null && u.getAuthority().startsWith(getPackageName())) continue;
            if (!"content".equals(u.getScheme())) continue;
            String type = getContentResolver().getType(u);
            if (type != null && type.startsWith("image/")) picture(u);
        }
    }

    void ask(String what) {
        try {
            switch (what) {
                case "take_photo": {
                    File dir = new File(getFilesDir(), "shots");
                    dir.mkdirs();
                    photo = new File(dir, "photo-" + System.currentTimeMillis() + ".jpg");
                    Intent i = new Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, Files.uri(photo));
                    i.setClipData(android.content.ClipData.newRawUri("", Files.uri(photo)));
                    i.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    startActivityForResult(i, PHOTO);
                    break;
                }
                case "pick_picture":
                    startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*"), PICTURE);
                    break;
                case "listen":
                    if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                        requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 3);
                        break;
                    }
                    Bridge.send("type", "note", "text", "");
                    Bridge.send("type", "listening", "on", true, "ready", false);
                    Voice.listen(this, new Voice.Heard() {
                        private String so = "";
                        private long told;
                        private boolean open;

                        private void tell(float loud) {
                            Bridge.send("type", "listening", "on", true, "ready", open, "level", loud, "text", so);
                        }

                        @Override
                        public void ready() {
                            open = true;
                            getWindow().getDecorView().performHapticFeedback(android.view.HapticFeedbackConstants.CONFIRM);
                            tell(0f);
                        }

                        @Override
                        public void level(float loud) {
                            // enough to look alive without redrawing for every sample
                            long now = android.os.SystemClock.uptimeMillis();
                            if (now - told < 80) return;
                            told = now;
                            tell(loud);
                        }

                        public void words(String text, boolean last) {
                            so = text;
                            if (!last) {
                                tell(.4f);
                                return;
                            }
                            Bridge.send("type", "listening", "on", false);
                            if (!text.isEmpty()) Bridge.send("type", "heard", "text", text, "send", true);
                        }

                        public void failed(String why) {
                            Bridge.send("type", "listening", "on", false);
                            Bridge.send("type", "note", "text", why);
                        }
                    });
                    break;
                case "stop_listening":
                    Voice.stopListening();
                    Bridge.send("type", "listening", "on", false);
                    break;
                case "request_permissions":
                    requestPermissions(new String[]{
                            Manifest.permission.RECORD_AUDIO, Manifest.permission.READ_CALENDAR, Manifest.permission.WRITE_CALENDAR,
                            Manifest.permission.READ_CONTACTS, Manifest.permission.ACCESS_COARSE_LOCATION,
                            Manifest.permission.ACCESS_FINE_LOCATION}, 4);
                    break;
                default:
            }
        } catch (Exception e) {
            Bridge.send("type", "note", "text", "That did not work: " + e.getMessage());
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] p, int[] granted) {
        if (code == 3 && granted.length > 0 && granted[0] == PackageManager.PERMISSION_GRANTED) ask("listen");
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        if (result != RESULT_OK) return;
        if (request == PHOTO && photo != null && photo.length() > 0) picture(Uri.fromFile(photo));
        else if (request == PICTURE && data != null) picture(data.getData());
    }

    /** Pictures are shrunk before a model sees them. */
    private void picture(Uri u) {
        new Thread(() -> {
            try {
                File f = Files.shrink(this, u);
                Bridge.send("type", "picture", "path", f.getAbsolutePath());
            } catch (Exception e) {
                Bridge.send("type", "note", "text", "The picture could not be read.");
            }
        }).start();
    }
}
