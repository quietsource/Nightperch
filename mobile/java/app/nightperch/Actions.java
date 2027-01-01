package app.nightperch;

import android.app.AlarmManager;
import android.app.Notification;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.SearchManager;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.database.Cursor;
import android.graphics.pdf.PdfDocument;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.location.Location;
import android.location.LocationManager;
import android.media.AudioManager;
import android.net.ConnectivityManager;
import android.net.NetworkCapabilities;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.StatFs;
import android.provider.AlarmClock;
import android.provider.CalendarContract;
import android.provider.ContactsContract;
import android.provider.Settings;
import android.text.Layout;
import android.text.StaticLayout;
import android.text.TextPaint;
import android.view.KeyEvent;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/** Everything the app and its tools ask of Android. */
final class Actions {
    private static String start(Context c, Intent i) throws Exception {
        i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        try {
            c.startActivity(i);
        } catch (ActivityNotFoundException e) {
            throw new Exception("no app on this phone can do that");
        }
        return "Done.";
    }

    static long time(String s) throws Exception {
        SimpleDateFormat f = new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US);
        return f.parse(s.replace('T', ' ')).getTime();
    }

    static String run(Context c, String method, JSONObject a) throws Exception {
        switch (method) {
            case "open_app": {
                String want = a.getString("name").toLowerCase(Locale.ROOT);
                PackageManager pm = c.getPackageManager();
                String best = null, label = null;
                for (ResolveInfo r : launchable(c)) {
                    String l = r.loadLabel(pm).toString();
                    String low = l.toLowerCase(Locale.ROOT);
                    if (low.equals(want) || (best == null && low.contains(want))) {
                        best = r.activityInfo.packageName;
                        label = l;
                        if (low.equals(want)) break;
                    }
                }
                if (best == null) throw new Exception("no installed app is called that");
                start(c, pm.getLaunchIntentForPackage(best));
                return "Opened " + label + ".";
            }
            case "list_apps": {
                List<String> names = new ArrayList<>();
                for (ResolveInfo r : launchable(c)) names.add(r.loadLabel(c.getPackageManager()).toString());
                java.util.Collections.sort(names);
                return String.join(", ", names);
            }
            case "open_url": {
                Uri u = Uri.parse(a.getString("url"));
                String scheme = u.getScheme() == null ? "" : u.getScheme().toLowerCase(Locale.ROOT);
                if (scheme.isEmpty()) u = Uri.parse("https://" + a.getString("url"));
                if (scheme.equals("file") || scheme.equals("content") || scheme.equals("intent")) throw new Exception("that kind of link is not opened");
                return start(c, new Intent(Intent.ACTION_VIEW, u));
            }
            case "set_alarm":
                return start(c, new Intent(AlarmClock.ACTION_SET_ALARM)
                        .putExtra(AlarmClock.EXTRA_HOUR, a.getInt("hour"))
                        .putExtra(AlarmClock.EXTRA_MINUTES, a.optInt("minute"))
                        .putExtra(AlarmClock.EXTRA_MESSAGE, a.optString("label"))
                        .putExtra(AlarmClock.EXTRA_SKIP_UI, true));
            case "set_timer": {
                int length = (int) Math.round(a.optDouble("minutes", 0) * 60) + a.optInt("seconds");
                if (length <= 0 || length > 86_400) throw new Exception("say how long: minutes, up to a day");
                return start(c, new Intent(AlarmClock.ACTION_SET_TIMER)
                        .putExtra(AlarmClock.EXTRA_LENGTH, length)
                        .putExtra(AlarmClock.EXTRA_MESSAGE, a.optString("label"))
                        .putExtra(AlarmClock.EXTRA_SKIP_UI, true));
            }
            case "create_event": {
                long begin = time(a.getString("start"));
                long end = a.has("end") ? time(a.getString("end")) : begin + 3_600_000;
                long calendar = -1;
                try (Cursor q = c.getContentResolver().query(CalendarContract.Calendars.CONTENT_URI,
                        new String[]{CalendarContract.Calendars._ID},
                        CalendarContract.Calendars.CALENDAR_ACCESS_LEVEL + ">=500", null,
                        CalendarContract.Calendars.IS_PRIMARY + " DESC")) {
                    if (q != null && q.moveToFirst()) calendar = q.getLong(0);
                }
                if (calendar < 0) {
                    // no writable calendar: hand it to the calendar app to save
                    return start(c, new Intent(Intent.ACTION_INSERT, CalendarContract.Events.CONTENT_URI)
                            .putExtra(CalendarContract.Events.TITLE, a.getString("title"))
                            .putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, begin)
                            .putExtra(CalendarContract.EXTRA_EVENT_END_TIME, end));
                }
                ContentValues v = new ContentValues();
                v.put(CalendarContract.Events.CALENDAR_ID, calendar);
                v.put(CalendarContract.Events.TITLE, a.getString("title"));
                v.put(CalendarContract.Events.DTSTART, begin);
                v.put(CalendarContract.Events.DTEND, end);
                v.put(CalendarContract.Events.EVENT_LOCATION, a.optString("location"));
                v.put(CalendarContract.Events.DESCRIPTION, a.optString("notes"));
                v.put(CalendarContract.Events.EVENT_TIMEZONE, java.util.TimeZone.getDefault().getID());
                c.getContentResolver().insert(CalendarContract.Events.CONTENT_URI, v);
                return "Added to the calendar.";
            }
            case "list_events": {
                long now = System.currentTimeMillis();
                long until = now + 86_400_000L * Math.max(1, Math.min(60, a.optInt("days", 7)));
                Uri u = CalendarContract.Instances.CONTENT_URI.buildUpon()
                        .appendPath(String.valueOf(now)).appendPath(String.valueOf(until)).build();
                StringBuilder out = new StringBuilder();
                SimpleDateFormat f = new SimpleDateFormat("EEE d MMM HH:mm", Locale.getDefault());
                try (Cursor q = c.getContentResolver().query(u, new String[]{
                        CalendarContract.Instances.TITLE, CalendarContract.Instances.BEGIN,
                        CalendarContract.Instances.EVENT_LOCATION}, null, null, CalendarContract.Instances.BEGIN)) {
                    int n = 0;
                    while (q != null && q.moveToNext() && n++ < 40) {
                        out.append(f.format(new Date(q.getLong(1)))).append(" — ").append(q.getString(0));
                        if (q.getString(2) != null && !q.getString(2).isEmpty()) out.append(" @ ").append(q.getString(2));
                        out.append('\n');
                    }
                }
                return out.length() == 0 ? "Nothing on the calendar in that time." : out.toString();
            }
            case "find_contact": {
                Uri u = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Phone.CONTENT_FILTER_URI, Uri.encode(a.getString("name")));
                StringBuilder out = new StringBuilder();
                try (Cursor q = c.getContentResolver().query(u, new String[]{
                        ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME, ContactsContract.CommonDataKinds.Phone.NUMBER}, null, null, null)) {
                    int n = 0;
                    while (q != null && q.moveToNext() && n++ < 10) out.append(q.getString(0)).append(": ").append(q.getString(1)).append('\n');
                }
                Uri e = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Email.CONTENT_FILTER_URI, Uri.encode(a.getString("name")));
                try (Cursor q = c.getContentResolver().query(e, new String[]{
                        ContactsContract.CommonDataKinds.Email.DISPLAY_NAME, ContactsContract.CommonDataKinds.Email.ADDRESS}, null, null, null)) {
                    int n = 0;
                    while (q != null && q.moveToNext() && n++ < 6) out.append(q.getString(0)).append(": ").append(q.getString(1)).append('\n');
                }
                return out.length() == 0 ? "No contact matches." : out.toString();
            }
            case "compose_sms":
                return start(c, new Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:" + Uri.encode(a.getString("to"))))
                        .putExtra("sms_body", a.optString("body"))) + " The person presses send.";
            case "compose_email":
                return start(c, new Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:"))
                        .putExtra(Intent.EXTRA_EMAIL, new String[]{a.optString("to")})
                        .putExtra(Intent.EXTRA_SUBJECT, a.optString("subject"))
                        .putExtra(Intent.EXTRA_TEXT, a.optString("body"))) + " The person presses send.";
            case "call_number":
                return start(c, new Intent(Intent.ACTION_DIAL, Uri.parse("tel:" + Uri.encode(a.getString("number")))));
            case "navigate":
                return start(c, new Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(a.getString("to")))));
            case "flashlight": {
                CameraManager cm = c.getSystemService(CameraManager.class);
                for (String id : cm.getCameraIdList()) {
                    Boolean flash = cm.getCameraCharacteristics(id).get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
                    if (flash != null && flash) {
                        cm.setTorchMode(id, a.getBoolean("on"));
                        return a.getBoolean("on") ? "Torch on." : "Torch off.";
                    }
                }
                throw new Exception("this phone has no torch");
            }
            case "set_volume": {
                AudioManager am = c.getSystemService(AudioManager.class);
                int max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
                int level = Math.round(max * Math.max(0, Math.min(100, a.getInt("percent"))) / 100f);
                am.setStreamVolume(AudioManager.STREAM_MUSIC, level, AudioManager.FLAG_SHOW_UI);
                return "Volume set.";
            }
            case "media": {
                String what = a.optString("action", "play_pause");
                int key = what.equals("next") ? KeyEvent.KEYCODE_MEDIA_NEXT
                        : what.equals("previous") ? KeyEvent.KEYCODE_MEDIA_PREVIOUS : KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE;
                AudioManager am = c.getSystemService(AudioManager.class);
                am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, key));
                am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_UP, key));
                return "Done.";
            }
            case "device_status": {
                Intent b = c.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
                int level = b.getIntExtra(BatteryManager.EXTRA_LEVEL, 0) * 100 / Math.max(1, b.getIntExtra(BatteryManager.EXTRA_SCALE, 100));
                boolean charging = b.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0;
                ConnectivityManager net = c.getSystemService(ConnectivityManager.class);
                NetworkCapabilities n = net.getNetworkCapabilities(net.getActiveNetwork());
                String link = n == null ? "offline" : n.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ? "Wi-Fi"
                        : n.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) ? "mobile data" : "connected";
                StatFs s = new StatFs(c.getFilesDir().getPath());
                return String.format(Locale.US, "Battery %d%%%s. Network: %s. Free storage: %.1f GB. Time: %s.", level,
                        charging ? " (charging)" : "", link, s.getAvailableBytes() / 1e9, new Date());
            }
            case "location": {
                LocationManager lm = c.getSystemService(LocationManager.class);
                Location best = null;
                for (String p : lm.getProviders(true)) {
                    Location l = lm.getLastKnownLocation(p);
                    if (l != null && (best == null || l.getTime() > best.getTime())) best = l;
                }
                if (best == null) throw new Exception("no location is known yet");
                String where = "";
                try {
                    List<android.location.Address> at = new android.location.Geocoder(c).getFromLocation(best.getLatitude(), best.getLongitude(), 1);
                    if (at != null && !at.isEmpty()) where = at.get(0).getAddressLine(0);
                } catch (Exception ignored) {
                }
                return String.format(Locale.US, "%.5f, %.5f %s", best.getLatitude(), best.getLongitude(), where);
            }
            case "get_clipboard": {
                ClipData d = c.getSystemService(ClipboardManager.class).getPrimaryClip();
                if (d == null || d.getItemCount() == 0) throw new Exception("the clipboard is empty, or Android keeps it from apps that are not on screen");
                return String.valueOf(d.getItemAt(0).coerceToText(c));
            }
            case "set_clipboard":
                c.getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Nightperch", a.getString("text")));
                return "Copied.";
            case "share_text":
                return start(c, Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain")
                        .putExtra(Intent.EXTRA_TEXT, a.getString("text")), "Share"));
            case "open_settings": {
                String page = a.optString("page");
                String action = page.equals("wifi") ? Settings.ACTION_WIFI_SETTINGS
                        : page.equals("bluetooth") ? Settings.ACTION_BLUETOOTH_SETTINGS
                        : page.equals("display") ? Settings.ACTION_DISPLAY_SETTINGS
                        : page.equals("sound") ? Settings.ACTION_SOUND_SETTINGS
                        : page.equals("battery") ? Intent.ACTION_POWER_USAGE_SUMMARY
                        : page.equals("apps") ? Settings.ACTION_APPLICATION_SETTINGS
                        : page.equals("location") ? Settings.ACTION_LOCATION_SOURCE_SETTINGS
                        : page.equals("notifications") ? "android.settings.NOTIFICATION_SETTINGS" : Settings.ACTION_SETTINGS;
                return start(c, new Intent(action));
            }
            case "notify":
                notify(c, a.optString("title", "Nightperch"), a.optString("text"), a.optString("conv"));
                return "Shown.";
            case "read_notifications":
                return Notes.read();
            case "read_screen":
            case "tap":
            case "type_text":
            case "scroll_screen":
            case "press":
                return Access.run(method, a);

            // ---- asked by the app itself ----
            case "busy":
                Work.set(c, a.optBoolean("on"));
                return "";
            case "speak":
                Voice.speak(c, a.getString("text"), null);
                return "";
            case "arm":
                arm(c, a.optLong("at"));
                return "";
            case "due_done":
                Alarms.done();
                return "";
            case "make_pdf":
                pdf(new File(a.getString("path")), a.getString("content"));
                return "";
            case "open_assistant_settings":
                return start(c, new Intent(Settings.ACTION_VOICE_INPUT_SETTINGS));
            case "open_accessibility":
                return start(c, new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS));
            case "open_notification_access":
                return start(c, new Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS));
            case "voice_mode":
                return start(c, new Intent(c, PanelActivity.class).putExtra("live", true));
            case "share_files": {
                JSONArray paths = a.getJSONArray("paths");
                ArrayList<Uri> uris = new ArrayList<>();
                for (int i = 0; i < paths.length(); i++) uris.add(Files.uri(new File(paths.getString(i))));
                if (uris.isEmpty()) throw new Exception("there is nothing to share");
                Intent i = new Intent(Intent.ACTION_SEND_MULTIPLE).setType("*/*").putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris);
                ClipData clip = ClipData.newRawUri("", uris.get(0));
                for (int n = 1; n < uris.size(); n++) clip.addItem(new ClipData.Item(uris.get(n)));
                i.setClipData(clip);
                i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                return start(c, Intent.createChooser(i, "Share").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION));
            }
            case "take_photo":
            case "pick_picture":
            case "pick_document":
            case "listen":
            case "stop_listening":
            case "request_permissions": {
                MainActivity m = Bridge.activity instanceof MainActivity ? (MainActivity) Bridge.activity : null;
                if (m == null) throw new Exception("open Nightperch first");
                Bridge.main.post(() -> m.ask(method));
                return "";
            }
            default:
                throw new Exception("unknown: " + method);
        }
    }

    private static List<ResolveInfo> launchable(Context c) {
        return c.getPackageManager().queryIntentActivities(new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0);
    }

    static void notify(Context c, String title, String text, String conv) {
        // a notification shows Markdown's marks as they are
        text = text.replace("**", "");
        Intent open = new Intent(c, MainActivity.class).putExtra("conv", conv);
        PendingIntent p = PendingIntent.getActivity(c, conv.hashCode(), open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification n = new Notification.Builder(c, "replies")
                .setSmallIcon(R.drawable.ic_stat)
                .setContentTitle(title)
                .setContentText(text)
                .setStyle(new Notification.BigTextStyle().bigText(text))
                .setVisibility(Notification.VISIBILITY_PRIVATE)
                .setContentIntent(p)
                .setAutoCancel(true)
                .build();
        c.getSystemService(NotificationManager.class).notify((int) System.currentTimeMillis(), n);
    }

    static void arm(Context c, long atSeconds) {
        AlarmManager am = c.getSystemService(AlarmManager.class);
        PendingIntent p = PendingIntent.getBroadcast(c, 1, new Intent(c, Alarms.class), PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        am.cancel(p);
        if (atSeconds <= 0) return;
        long at = Math.max(System.currentTimeMillis() + 5000, atSeconds * 1000);
        if (android.os.Build.VERSION.SDK_INT < 31 || am.canScheduleExactAlarms()) am.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, p);
        else am.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, p);
    }

    /** A4 pages of wrapped text. */
    private static void pdf(File to, String content) throws Exception {
        final int w = 595, h = 842, m = 56;
        TextPaint paint = new TextPaint(TextPaint.ANTI_ALIAS_FLAG);
        paint.setTextSize(11);
        StaticLayout layout = StaticLayout.Builder.obtain(content, 0, content.length(), paint, w - 2 * m)
                .setAlignment(Layout.Alignment.ALIGN_NORMAL).setLineSpacing(3, 1).build();
        PdfDocument doc = new PdfDocument();
        int line = 0, page = 1;
        do {
            int first = line, top = layout.getLineTop(first);
            while (line < layout.getLineCount() && layout.getLineBottom(line) - top <= h - 2 * m) line++;
            if (line == first) line++;
            PdfDocument.Page p = doc.startPage(new PdfDocument.PageInfo.Builder(w, h, page++).create());
            p.getCanvas().translate(m, m - top);
            p.getCanvas().clipRect(0, top, w - 2 * m, layout.getLineBottom(line - 1));
            layout.draw(p.getCanvas());
            doc.finishPage(p);
        } while (line < layout.getLineCount() && page < 200);
        try (FileOutputStream out = new FileOutputStream(to)) {
            doc.writeTo(out);
        }
        doc.close();
    }
}
