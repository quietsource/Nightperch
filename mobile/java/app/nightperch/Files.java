package app.nightperch;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;

/** Lends the app's own documents and pictures to the app they are shared with. Nothing else. */
public class Files extends ContentProvider {
    private static final String AUTHORITY = "app.nightperch.files";

    /** A copy of a picture small enough for a model, among the app's own files. */
    static File shrink(android.content.Context c, Uri u) throws Exception {
        android.graphics.ImageDecoder.Source source = "file".equals(u.getScheme())
                ? android.graphics.ImageDecoder.createSource(new File(u.getPath()))
                : android.graphics.ImageDecoder.createSource(c.getContentResolver(), u);
        android.graphics.Bitmap b = android.graphics.ImageDecoder.decodeBitmap(source, (d, info, s) -> {
            int big = Math.max(info.getSize().getWidth(), info.getSize().getHeight());
            d.setTargetSampleSize(Math.max(1, big / 1280));
            d.setAllocator(android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE);
        });
        File dir = new File(c.getFilesDir(), "shots");
        dir.mkdirs();
        File f = new File(dir, "picture-" + System.nanoTime() + ".jpg");
        try (java.io.FileOutputStream o = new java.io.FileOutputStream(f)) {
            b.compress(android.graphics.Bitmap.CompressFormat.JPEG, 85, o);
        }
        return f;
    }

    static Uri uri(File f) {
        return new Uri.Builder().scheme("content").authority(AUTHORITY)
                .appendPath(f.getParentFile().getName()).appendPath(f.getName()).build();
    }

    private File file(Uri u) throws FileNotFoundException {
        if (u.getPathSegments().size() != 2) throw new FileNotFoundException();
        String dir = u.getPathSegments().get(0);
        if (!dir.equals("documents") && !dir.equals("shots")) throw new FileNotFoundException();
        File root = new File(getContext().getFilesDir(), dir);
        File f = new File(root, u.getPathSegments().get(1));
        try {
            if (!f.getCanonicalPath().startsWith(root.getCanonicalPath() + File.separator)) throw new FileNotFoundException();
        } catch (IOException e) {
            throw new FileNotFoundException();
        }
        return f;
    }

    @Override
    public ParcelFileDescriptor openFile(Uri u, String mode) throws FileNotFoundException {
        return ParcelFileDescriptor.open(file(u), ParcelFileDescriptor.parseMode(mode));
    }

    @Override
    public Cursor query(Uri u, String[] projection, String s, String[] args, String order) {
        MatrixCursor c = new MatrixCursor(new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE});
        try {
            File f = file(u);
            c.addRow(new Object[]{f.getName(), f.length()});
        } catch (FileNotFoundException ignored) {
        }
        return c;
    }

    @Override
    public boolean onCreate() {
        return true;
    }

    @Override
    public String getType(Uri u) {
        String n = u.getLastPathSegment() == null ? "" : u.getLastPathSegment();
        String ext = n.substring(n.lastIndexOf('.') + 1);
        String type = android.webkit.MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext);
        return type == null ? "application/octet-stream" : type;
    }

    @Override
    public Uri insert(Uri u, ContentValues v) {
        return null;
    }

    @Override
    public int delete(Uri u, String s, String[] a) {
        return 0;
    }

    @Override
    public int update(Uri u, ContentValues v, String s, String[] a) {
        return 0;
    }
}
