package app.nightperch;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;

import java.io.File;

/** Gets a photo or a picture for the assistant panel, then shows the panel with it. */
public class PickActivity extends Activity {
    private File photo;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (saved != null) {
            String p = saved.getString("photo");
            photo = p == null ? null : new File(p);
            return;
        }
        try {
            if ("camera".equals(getIntent().getStringExtra("how"))) {
                File dir = new File(getFilesDir(), "shots");
                dir.mkdirs();
                photo = new File(dir, "photo-" + System.currentTimeMillis() + ".jpg");
                Intent i = new Intent(MediaStore.ACTION_IMAGE_CAPTURE).putExtra(MediaStore.EXTRA_OUTPUT, Files.uri(photo));
                i.setClipData(ClipData.newRawUri("", Files.uri(photo)));
                i.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivityForResult(i, 1);
            } else {
                startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*"), 2);
            }
        } catch (Exception e) {
            android.widget.Toast.makeText(this, "No app on this phone can do that", android.widget.Toast.LENGTH_SHORT).show();
            finish();
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (photo != null) out.putString("photo", photo.getAbsolutePath());
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        Uri u = null;
        if (result == RESULT_OK && request == 1 && photo != null && photo.length() > 0) u = Uri.fromFile(photo);
        else if (result == RESULT_OK && data != null) u = data.getData();
        Intent panel = new Intent(this, PanelActivity.class);
        try {
            if (u != null) panel.putExtra("image", Files.shrink(this, u).getAbsolutePath());
        } catch (Exception e) {
            android.widget.Toast.makeText(this, "The picture could not be read", android.widget.Toast.LENGTH_SHORT).show();
        }
        startActivity(panel);
        finish();
    }
}
