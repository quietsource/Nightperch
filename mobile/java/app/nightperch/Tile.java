package app.nightperch;

import android.app.PendingIntent;
import android.content.Intent;
import android.service.quicksettings.TileService;

/** Quick Settings tile: the panel from anywhere. */
public class Tile extends TileService {
    @SuppressWarnings("deprecation")
    @Override
    public void onClick() {
        Intent i = new Intent(this, PanelActivity.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        if (android.os.Build.VERSION.SDK_INT >= 34) {
            startActivityAndCollapse(PendingIntent.getActivity(this, 0, i, PendingIntent.FLAG_IMMUTABLE));
        } else {
            startActivityAndCollapse(i);
        }
    }
}
