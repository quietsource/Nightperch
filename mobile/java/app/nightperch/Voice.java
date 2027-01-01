package app.nightperch;

import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ResolveInfo;
import android.os.Bundle;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;

import java.util.ArrayList;

/** Hearing and speaking, with the phone's own engines. */
final class Voice {
    interface Heard {
        void words(String text, boolean last);

        void failed(String why);

        /** The microphone is open: speaking now will be heard. */
        default void ready() {
        }

        /** How loud it is, 0 to 1. */
        default void level(float loud) {
        }

        /** They stopped speaking; the words are being worked out. */
        default void ended() {
        }
    }

    /** What the screen can follow while a reply is read out. */
    interface Speaking {
        void started();

        void word();
    }

    private static TextToSpeech tts;
    private static boolean ready;
    private static SpeechRecognizer ear;

    static void speak(Context c, String text, Runnable after) {
        speak(c, text, after, null);
    }

    static void speak(Context c, String text, Runnable after, Speaking show) {
        Bridge.main.post(() -> {
            String plain = text.replaceAll("```[\\s\\S]*?```", " code. ").replaceAll("[*_#`>|]", "");
            if (plain.length() > 3500) plain = plain.substring(0, 3500);
            final String said = plain;
            Runnable go = () -> {
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    public void onStart(String id) {
                        if (show != null) Bridge.main.post(show::started);
                    }

                    @Override
                    public void onRangeStart(String id, int from, int to, int frame) {
                        if (show != null) Bridge.main.post(show::word);
                    }

                    public void onDone(String id) {
                        if (after != null) Bridge.main.post(after);
                    }

                    public void onError(String id) {
                        onDone(id);
                    }
                });
                tts.speak(said, TextToSpeech.QUEUE_FLUSH, null, "reply");
            };
            if (ready) go.run();
            else tts = new TextToSpeech(c.getApplicationContext(), status -> {
                ready = status == TextToSpeech.SUCCESS;
                if (ready) go.run();
            });
        });
    }

    static void hush() {
        if (tts != null) tts.stop();
    }

    static void stopListening() {
        if (ear != null) {
            ear.destroy();
            ear = null;
        }
    }

    /** The default recognizer may be our own placeholder once we are the assistant, so pick a real one. */
    private static SpeechRecognizer recognizer(Context c) {
        if (android.os.Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(c)) {
            return SpeechRecognizer.createOnDeviceSpeechRecognizer(c);
        }
        for (ResolveInfo r : c.getPackageManager().queryIntentServices(new Intent("android.speech.RecognitionService"), 0)) {
            if (!r.serviceInfo.packageName.equals(c.getPackageName())) {
                return SpeechRecognizer.createSpeechRecognizer(c, new ComponentName(r.serviceInfo.packageName, r.serviceInfo.name));
            }
        }
        return null;
    }

    static void listen(Context c, Heard heard) {
        Bridge.main.post(() -> {
            hush();
            stopListening();
            ear = recognizer(c);
            if (ear == null) {
                heard.failed("This phone has no speech recognition.");
                return;
            }
            ear.setRecognitionListener(new RecognitionListener() {
                public void onReadyForSpeech(Bundle b) {
                    heard.ready();
                }

                public void onBeginningOfSpeech() {
                }

                public void onRmsChanged(float v) {
                    // recognisers report roughly -2 (quiet) to 10 (loud)
                    heard.level(Math.max(0f, Math.min(1f, (v + 2f) / 12f)));
                }

                public void onBufferReceived(byte[] b) {
                }

                public void onEndOfSpeech() {
                    heard.ended();
                }

                public void onEvent(int type, Bundle b) {
                }

                public void onError(int error) {
                    heard.failed(error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS
                            ? "Allow the microphone for Nightperch first." : "I did not catch that.");
                }

                private String best(Bundle b) {
                    ArrayList<String> all = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    return all == null || all.isEmpty() ? "" : all.get(0);
                }

                public void onResults(Bundle b) {
                    heard.words(best(b), true);
                }

                public void onPartialResults(Bundle b) {
                    String s = best(b);
                    if (!s.isEmpty()) heard.words(s, false);
                }
            });
            ear.startListening(new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                    .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true));
        });
    }
}
