"""Exercise the Android writer and desktop decoder on synthetic VFR input.

Run after android/build.ps1 with the desktop test Python, FFmpeg and FFprobe.
The JVM uses small stand-ins for Android framework access. There is no camera,
microphone or OS lifecycle test here. Media3, Clip and the ingest checks are real.
"""
from pathlib import Path
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pose2sim_pipeline_gui.capture_media import check_phone


# Only the platform methods invoked by this test are available on the host.
FRAMEWORK = {
    "os.SystemClock": """
        public static long elapsedRealtime() { return System.nanoTime()/1000000L; }
        public static long elapsedRealtimeNanos() { return System.nanoTime(); }
    """,
    "os.Build": """
        public static final String MANUFACTURER="Model", MODEL="Mock", DEVICE="test";
        public static class VERSION { public static int SDK_INT=35; public static String RELEASE="15"; }
    """,
    "media.MediaFormat": """
        public java.nio.ByteBuffer[] csd;
        public String mime;
        public String getString(String key) { return mime; }
        public java.nio.ByteBuffer getByteBuffer(String key) { return csd[key.equals("csd-0")?0:1]; }
        public int getInteger(String key) { return key.equals("width")?640:360; }
    """,
    "util.SparseArray<T>": """
        java.util.TreeMap<Integer,T> backing=new java.util.TreeMap<>();
        public void put(int k,T v) { backing.put(k,v); }
        public void append(int k,T v) { backing.put(k,v); }
        public T get(int k) { return backing.get(k); }
        public int size() { return backing.size(); }
        public T valueAt(int i) { return new java.util.ArrayList<T>(backing.values()).get(i); }
    """,
    "os.Bundle": "public static final Bundle EMPTY=new Bundle();",
    "text.TextUtils": """
        public static boolean isEmpty(CharSequence s) { return s==null||s.length()==0; }
        public static boolean equals(CharSequence a,CharSequence b) { return java.util.Objects.equals(a,b); }
    """,
}

DRIVER = """
import cn.motionlab.capture.*;
import org.json.JSONObject;
import java.io.*;
import android.media.MediaFormat;
import java.nio.ByteBuffer;

class MuxTest {
    static ByteBuffer get(DataInputStream src) throws Exception {
        int length = src.readInt();
        return ByteBuffer.wrap(src.readNBytes(length)).asReadOnlyBuffer();
    }
    public static void main(String[] args) throws Exception {
        JSONObject settings = new JSONObject().put("capture", "a".repeat(32))
            .put("device", "b".repeat(32)).put("fps", 60);
        SampleTimes times = new SampleTimes(true);
        Clip clip = new Clip(new File(args[0]), settings, 90, times, true, 1L, 2L);
        try (DataInputStream src = new DataInputStream(new FileInputStream("packets"));
             DataInputStream mic = new DataInputStream(new FileInputStream("audio"))) {
            MediaFormat format = new MediaFormat();
            format.mime = args[1];
            format.csd = new ByteBuffer[]{get(src), format.mime.equals("video/avc") ? get(src) : null};
            clip.open(settings, format);
            long origin = 1123000011L, ts = origin;
            int sample = 0;
            for (int i = 0; i < 185; i++) {
                long ns = ts * 1000L + 81;
                times.sensor(ns);
                clip.sensor(new JSONObject().put("kind","sensor").put("sensor_ns",ns));
                clip.writeVideo(get(src), ts, i % 30 == 0);
                while (sample * 1024000000L / 48000 <= ts - origin) {
                    clip.writeAudio(get(mic), origin + sample * 1024000000L / 48000);
                    sample++;
                }
                ts += i % 5 == 0 ? 16923L : 16651L;
            }
            // Leaving the JVM without calling finish simulates an interrupted writer.
            if (args[0].equals(".")) clip.finish(settings, "");
        }
    }
}
"""


def build(tmp, codec):
    tools = ROOT / "MotionLab-Local/build/android"
    java_home = next(tools.glob("zulu*-jdk17*"), Path(os.environ.get("JAVA_HOME", "")))
    jdk = java_home / "bin"
    gradle = tools / "gradle-home/caches"
    transforms = gradle / "8.13/transforms"
    cp = [ROOT / "android/app/build/tmp/kotlin-classes/debug"]
    cp.extend(transforms.glob("*/transformed/media3-*-1.9.3-runtime.jar"))
    for name in ("guava-*-android.jar", "json-20250517.jar", "kotlin-stdlib-2.2.21.jar", "failureaccess-*.jar"):
        cp.extend((gradle / "modules-2/files-2.1").glob("*/*/*/*/" + name))
    cp.extend(transforms.glob("*/transformed/android.jar"))
    files = []
    for key, body in FRAMEWORK.items():
        package, cls = key.split(".")
        file = tmp / (cls.split("<")[0] + ".java")
        file.write_text(f"package android.{package}; public class {cls} {{ {body} }}")
        files.append(file)
    (tmp / "MuxTest.java").write_text(DRIVER)
    classpath = os.pathsep.join([".", *map(str, cp)])
    subprocess.run([jdk / "javac.exe", "-cp", classpath, "-d", ".", *files, "MuxTest.java"],
                   check=True, cwd=tmp)
    (tmp / "interrupted").mkdir()
    for target in (".", "interrupted"):
        subprocess.run([jdk / "java.exe", "-cp", classpath, "MuxTest", target, "video/"+codec], check=True, cwd=tmp)


def fixture(tmp, codec):
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    encoder, fmt = ("x265", "hevc") if codec == "hevc" else ("x264", "h264")
    subprocess.run([*cmd, "testsrc2=duration=4:size=640x360:rate=60", "-frames:v", "185",
                    "-c:v", "lib"+encoder, "-preset", "ultrafast", "-"+encoder+"-params",
                    "bframes=0:scenecut=0:keyint=30:aud=1:open-gop=0", "-f", fmt, "test."+fmt],
                   check=True, cwd=tmp)
    subprocess.run([*cmd, "anullsrc=r=48000:cl=mono", "-t", "4", "-c:a", "aac", "-f", "adts",
                    "test.aac"], check=True, cwd=tmp)
    for name, dst in (("test."+fmt, "packets"), ("test.aac", "audio")):
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_packets", "-of", "json", name], cwd=tmp)
        raw = (tmp / name).read_bytes()
        with (tmp / dst).open("wb") as output:
            def put(data):
                output.write(struct.pack(">i", len(data)) + data)
            if dst == "packets" and codec == "hevc":
                parts = re.split(rb"\x00\x00\x00?\x01", raw)[:6]
                initial = [b"\x00\x00\x00\x01"+part for part in parts if part and part[0] >> 1 in (32, 33, 34)]
                assert len(initial) == 3
                put(b"".join(initial))
            elif dst == "packets":
                for csd in re.split(rb"\x00\x00\x00?\x01", raw)[:4]:
                    if csd and csd[0] & 31 in (7, 8):
                        put(b"\x00\x00\x00\x01" + csd)
            for index, packet in enumerate(json.loads(probe)["packets"]):
                if dst == "packets":
                    assert ("K" in packet["flags"]) == (index % 30 == 0)
                i = int(packet["pos"])
                # FFmpeg's AAC fixture has a 7-byte ADTS header, MediaCodec emits raw AAC.
                put(raw[i + (7 if name == "test.aac" else 0):i + int(packet["size"])])


def run(tmp, codec):
    fixture(tmp, codec)
    build(tmp, codec)
    streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
                         "-show_streams", "-of", "json", "video.mp4"], cwd=tmp))["streams"]
    video, audio = streams
    assert video["codec_name"] == ("hevc" if codec == "hevc" else "h264")
    assert video["nb_read_frames"] == "185"
    assert video["side_data_list"][0]["rotation"] == -90
    assert audio["codec_name"] == "aac" and int(audio["nb_read_frames"]) > 140
    rows = [json.loads(line) for line in (tmp / "frames.jsonl").read_text().splitlines()]
    times = [row["pts_us"] for row in rows if row["kind"] == "sample"]
    probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v",
                       "-show_packets", "-of", "json", "video.mp4"], cwd=tmp))["packets"]
    assert len(probe) == len(times) == 185
    diff = [abs(round(float(p["pts_time"]) * 1_000_000) - t) for p, t in zip(probe, times)]
    assert max(diff) <= 6
    meta, report = check_phone(tmp, "a" * 32, "b" * 32)
    assert report["clock_verified"] and not report["warnings"]
    assert meta["audioSamples"] == int(audio["nb_read_frames"])
    print(f"185 frames, {meta['audioSamples']} AAC packets. Max rounding error {max(diff)} us.")
    print(report)
    partial = tmp / "interrupted"
    assert not (partial / "video.mp4").exists()
    assert all((partial / name).stat().st_size for name in
               ("video.part.mp4", "meta.part.json", "frames.part.jsonl"))
    unfinished = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", "video.part.mp4"],
        cwd=partial))["streams"][0]
    assert 0 < int(unfinished["nb_read_frames"]) <= len(times)
    print(f"Interrupted export: {unfinished['nb_read_frames']}/{len(times)} frames decodable.")


if __name__ == "__main__":
    for codec in ("avc", "hevc"):
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp), codec)
