package com.example.mobilenetv2_onnx;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Bundle;
import android.util.Log;
import android.widget.Button;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.*;
import java.util.*;
import java.util.stream.IntStream;

import ai.onnxruntime.*;
import ai.onnxruntime.providers.NNAPIFlags;

public class MainActivity extends Activity {

    private static final String TAG = "ORT_DEMO";

    private TextView tvInfo, tvResult;
    private OrtEnvironment env;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        tvInfo   = findViewById(R.id.tvInfo);
        tvResult = findViewById(R.id.tvResult);

        env = OrtEnvironment.getEnvironment();

        // 자산 복사
        File qdqModel  = copyAsset("mobilenetv2-12-qdq.onnx");
        File int8Model = copyAsset("mobilenetv2-12-int8.onnx");
        File labels    = copyAssetOptional("labels.txt");
        File demoImg   = copyAssetOptional("demo.jpg");

        Button btnQdqNnapi  = findViewById(R.id.btnRunQdqNnapi);
        Button btnQdqCpu    = findViewById(R.id.btnRunQdqCpu);
        Button btnInt8Nnapi = findViewById(R.id.btnRunInt8Nnapi);
        Button btnInt8Cpu   = findViewById(R.id.btnRunInt8Cpu);

        btnQdqNnapi.setOnClickListener(v -> {
            Log.i(TAG, "Click: QDQ + NNAPI (CPU_DISABLED=true, CPU_ONLY=false)");
            runModel(qdqModel.getAbsolutePath(), true, true, false, true, demoImg, "QDQ_NNAPI");
        });

        btnQdqCpu.setOnClickListener(v -> {
            Log.i(TAG, "Click: QDQ + CPU_ONLY");
            runModel(qdqModel.getAbsolutePath(), false, false, true, true, demoImg, "QDQ_CPU");
        });

        btnInt8Nnapi.setOnClickListener(v -> {
            Log.i(TAG, "Click: INT8-IO + NNAPI (CPU_DISABLED=true, CPU_ONLY=false)");
            runModel(int8Model.getAbsolutePath(), true, true, false, false, demoImg, "INT8_NNAPI");
        });

        btnInt8Cpu.setOnClickListener(v -> {
            Log.i(TAG, "Click: INT8-IO + CPU_ONLY");
            runModel(int8Model.getAbsolutePath(), false, false, true, false, demoImg, "INT8_CPU");
        });

        tvInfo.setText(
                "ONNX Runtime + NNAPI quick test (Java)\n" +
                        "QDQ: " + qdqModel.getName() + "\n" +
                        "INT8 IO: " + int8Model.getName() + "\n" +
                        "NNAPI logs: setprop debug.nn.vlog all; logcat | grep -i nnapi\n" +
                        "Profile: " + new File(getFilesDir(), "ort_profile.json").getAbsolutePath() + "\n"
        );
    }

    private void runModel(String modelPath,
                          boolean useNnapi,
                          boolean cpuDisabled,
                          boolean cpuOnly,
                          boolean isQdq /*버튼 표기용 - 실제 처리엔 자동감지*/,
                          File demoImg,
                          String runTag) {
        try {
            OrtSession.SessionOptions so = new OrtSession.SessionOptions();
            // 세션 로그 (VERBOSE)
            so.setLoggerId("ORTDemo-" + runTag);
            so.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE);
            so.setSessionLogVerbosityLevel(1);
            // 그래프 최적화 최대로
            so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

            // 프로파일: 앱 내부 저장소
            File profFile = new File(getFilesDir(), "ort_profile.json");
            so.enableProfiling(profFile.getAbsolutePath());
            Log.i(TAG, "Enable profiling to: " + profFile.getAbsolutePath());

            if (useNnapi) {
                EnumSet<NNAPIFlags> flags = EnumSet.noneOf(NNAPIFlags.class);
                if (cpuOnly)     flags.add(NNAPIFlags.CPU_ONLY);     // NNAPI 내부 CPU 우선
                if (cpuDisabled) flags.add(NNAPIFlags.CPU_DISABLED); // NNAPI 내부 CPU fallback 금지
                // QDQ + NCHW 모델일 때 시도해볼 수 있는 옵션(기기 호환성 따라 다름)
                // flags.add(NNAPIFlags.USE_NCHW);
                // FP 경로일 때(모델/기기 지원 시) 속도/메모리 이점
                // flags.add(NNAPIFlags.USE_FP16);
                so.addNnapi(flags);
                Log.i(TAG, "SessionOptions.addNnapi: flags=" + flags);
            } else {
                // CPU EP 명시 추가
                so.addCPU(true);
                Log.i(TAG, "SessionOptions.addCPU(useArena=true)");
            }

            OrtSession session = env.createSession(modelPath, so);
            Log.i(TAG, "Session created. model=" + new File(modelPath).getName());

            // 입력 텐서 정보 읽어서 dtype/레이아웃 자동 감지
            String inputName = session.getInputNames().iterator().next();
            TensorInfo ti = (TensorInfo) session.getInputInfo().get(inputName).getInfo();
            OnnxJavaType inType = ti.type;   // FLOAT 또는 UINT8 등
            long[] shape = ti.getShape();    // [1,3,224,224] 또는 [1,224,224,3] 등

            // NHWC/NCHW 추정
            boolean isNHWC = (shape.length == 4 && shape[3] == 3);
            int h = (int) (isNHWC ? shape[1] : shape[2]);
            int w = (int) (isNHWC ? shape[2] : shape[3]);

            Bitmap bmp = (demoImg != null && demoImg.exists())
                    ? BitmapFactory.decodeFile(demoImg.getAbsolutePath())
                    : Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);

            OnnxTensor inputTensor;
            if (inType == OnnxJavaType.FLOAT) {
                // float 입력 기대 → 정규화(+mean/std) 포함
                FloatBuffer fb = isNHWC
                        ? bitmapToFloatNHWC(bmp, w, h, true)
                        : bitmapToFloatNCHW(bmp, w, h, true);
                inputTensor = OnnxTensor.createTensor(
                        env,
                        fb,
                        isNHWC ? new long[]{1, h, w, 3} : new long[]{1, 3, h, w}
                );
            } else if (inType == OnnxJavaType.UINT8) {
                // uint8 입력 기대 → 0..255 그대로
                ByteBuffer bb = isNHWC
                        ? bitmapToUint8NHWC(bmp, w, h)
                        : bitmapToUint8NCHW(bmp, w, h);
                inputTensor = OnnxTensor.createTensor(
                        env,
                        bb,
                        isNHWC ? new long[]{1, h, w, 3} : new long[]{1, 3, h, w},
                        OnnxJavaType.UINT8
                );
            } else {
                throw new IllegalArgumentException("Unsupported input type: " + inType);
            }

            Map<String, OnnxTensor> feeds = new HashMap<>();
            feeds.put(inputName, inputTensor);

            // RunOptions 로그/태그
            OrtSession.RunOptions runOpts = new OrtSession.RunOptions();
            runOpts.setRunTag(runTag);
            runOpts.setLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE);
            runOpts.setLogVerbosityLevel(1);

            long t0 = System.nanoTime();
            OrtSession.Result result = session.run(feeds, runOpts);
            long t1 = System.nanoTime();

            Object val = result.get(0).getValue();
            float[] scores = (val instanceof float[][]) ? ((float[][]) val)[0] : (float[]) val;

            int[] top5 = topK(scores, 5);
            StringBuilder sb = new StringBuilder();
            sb.append("Model: ").append(new File(modelPath).getName()).append("\n");
            sb.append(String.format(Locale.US, "Latency: %.2f ms\n", (t1 - t0)/1e6));

            // 프로파일 종료 및 파일 경로 수집
            String profOut = session.endProfiling();
            Log.i(TAG, "Profiling ended. Output path=" + profOut);

            // endProfiling() 경로 플러시 지연 대응
            File out = (profOut != null) ? new File(profOut) : null;
            int tries = 0;
            while ((out == null || !out.exists()) && tries < 5) {
                try { Thread.sleep(100); } catch (InterruptedException ignored) {}
                out = (profOut != null) ? new File(profOut) : null;
                tries++;
            }
            // 존재 안 하면 우리가 지정한 내부 파일로 폴백
            String scanPath = (out != null && out.exists())
                    ? out.getAbsolutePath()
                    : (new File(getFilesDir(), "ort_profile.json").exists()
                    ? new File(getFilesDir(), "ort_profile.json").getAbsolutePath()
                    : null);

            String epSummary = (scanPath != null) ? scanEpFromProfile(scanPath) : "profile not found";
            Log.i(TAG, "EP Summary (from profile scan): " + epSummary);

            sb.append("(EP summary: ").append(epSummary).append(")\n");
            sb.append("(Full logs in logcat; profile: ").append(profOut).append(")\n");

            List<String> lbs = readLabelsIfExists();
            for (int i=0;i<top5.length;i++) {
                int idx = top5[i];
                String name = (lbs != null && idx < lbs.size()) ? lbs.get(idx) : ("cls_"+idx);
                sb.append(String.format(Locale.US, "%d. %s (idx=%d, prob=%.4f)\n",
                        i+1, name, idx, softmaxProb(scores, idx)));
            }

            result.close();
            inputTensor.close();
            session.close();

            tvResult.setText(sb.toString());

        } catch (Exception e) {
            Log.e(TAG, "runModel ERROR", e);
            tvResult.setText("ERROR: " + e.getMessage());
        }
    }

    /** 프로파일 JSON 텍스트를 가볍게 스캔해서 어떤 EP 흔적이 있는지 요약합니다. */
    private String scanEpFromProfile(String profilePath) {
        try {
            if (profilePath == null) return "profile: null";
            File f = new File(profilePath);
            if (!f.exists()) return "profile not found";
            String s = new String(java.nio.file.Files.readAllBytes(f.toPath()));
            boolean hasNNAPI   = s.contains("NNAPI") || s.contains("NnapiExecutionProvider");
            boolean hasCPU     = s.contains("CPUExecutionProvider");
            boolean hasXNNPACK = s.contains("XnnpackExecutionProvider") || s.contains("XNNPACK");
            boolean hasACL     = s.contains("AclExecutionProvider") || s.contains("ACL");
            List<String> used = new ArrayList<>();
            if (hasNNAPI)   used.add("NNAPI");
            if (hasCPU)     used.add("CPU");
            if (hasXNNPACK) used.add("XNNPACK");
            if (hasACL)     used.add("ACL");
            if (used.isEmpty()) return "no EP tag found in profile (check logcat)";
            return String.join(",", used);
        } catch (Exception e) {
            Log.w(TAG, "scanEpFromProfile failed: " + e.getMessage());
            return "scan failed: " + e.getMessage();
        }
    }

    // ====== 이미지 → 텐서 변환 (모델 입력 dtype/레이아웃에 맞춰 사용) ======

    private FloatBuffer bitmapToFloatNCHW(Bitmap bmp, int w, int h, boolean normalize) {
        Bitmap resized = Bitmap.createScaledBitmap(bmp, w, h, true);
        int[] px = new int[w*h];
        resized.getPixels(px, 0, w, 0, 0, w, h);
        float[] mean = {0.485f, 0.456f, 0.406f}, std = {0.229f, 0.224f, 0.225f};
        FloatBuffer fb = ByteBuffer.allocateDirect(4 * 3 * w * h).order(ByteOrder.nativeOrder()).asFloatBuffer();
        for (int c=0;c<3;c++) {
            for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
                int p = px[y*w + x];
                float r=((p>>16)&0xFF)/255f, g=((p>>8)&0xFF)/255f, b=(p&0xFF)/255f;
                float v = (c==0? r : c==1? g : b);
                if (normalize) v = (v - mean[c]) / std[c];
                fb.put(v);
            }
        }
        fb.rewind();
        return fb;
    }

    private FloatBuffer bitmapToFloatNHWC(Bitmap bmp, int w, int h, boolean normalize) {
        Bitmap resized = Bitmap.createScaledBitmap(bmp, w, h, true);
        int[] px = new int[w*h];
        resized.getPixels(px, 0, w, 0, 0, w, h);
        float[] mean = {0.485f, 0.456f, 0.406f}, std = {0.229f, 0.224f, 0.225f};
        FloatBuffer fb = ByteBuffer.allocateDirect(4 * w * h * 3).order(ByteOrder.nativeOrder()).asFloatBuffer();
        for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
            int p = px[y*w + x];
            float r=((p>>16)&0xFF)/255f, g=((p>>8)&0xFF)/255f, b=(p&0xFF)/255f;
            if (normalize) {
                fb.put((r-mean[0])/std[0]).put((g-mean[1])/std[1]).put((b-mean[2])/std[2]);
            } else {
                fb.put(r).put(g).put(b);
            }
        }
        fb.rewind();
        return fb;
    }

    private ByteBuffer bitmapToUint8NCHW(Bitmap bmp, int w, int h) {
        Bitmap resized = Bitmap.createScaledBitmap(bmp, w, h, true);
        int[] px = new int[w*h];
        resized.getPixels(px, 0, w, 0, 0, w, h);
        ByteBuffer bb = ByteBuffer.allocateDirect(w * h * 3).order(ByteOrder.nativeOrder());
        for (int c=0;c<3;c++) {
            for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
                int p = px[y*w + x];
                int v = (c==0)? ((p>>16)&0xFF) : (c==1)? ((p>>8)&0xFF) : (p&0xFF);
                bb.put((byte)(v & 0xFF));
            }
        }
        bb.rewind();
        return bb;
    }

    private ByteBuffer bitmapToUint8NHWC(Bitmap bmp, int w, int h) {
        Bitmap resized = Bitmap.createScaledBitmap(bmp, w, h, true);
        int[] px = new int[w*h];
        resized.getPixels(px, 0, w, 0, 0, w, h);
        ByteBuffer bb = ByteBuffer.allocateDirect(w * h * 3).order(ByteOrder.nativeOrder());
        for (int y=0;y<h;y++) for (int x=0;x<w;x++) {
            int p = px[y*w + x];
            bb.put((byte)((p>>16)&0xFF));
            bb.put((byte)((p>>8)&0xFF));
            bb.put((byte)(p & 0xFF));
        }
        bb.rewind();
        return bb;
    }

    // ====== 공통 유틸 ======

    private int[] topK(float[] arr, int k) {
        return IntStream.range(0, arr.length)
                .boxed()
                .sorted((a,b) -> Float.compare(arr[b], arr[a]))
                .limit(k)
                .mapToInt(i -> i)
                .toArray();
    }

    private double softmaxProb(float[] scores, int index) {
        float max = Float.NEGATIVE_INFINITY;
        for (float v : scores) if (v > max) max = v;
        double sum = 0.0;
        for (float v : scores) sum += Math.exp(v - max);
        return Math.exp(scores[index] - max) / sum;
    }

    private List<String> readLabelsIfExists() {
        try {
            File f = new File(getFilesDir(), "labels.txt");
            if (!f.exists()) return null;
            return java.nio.file.Files.readAllLines(f.toPath());
        } catch (Exception e) { return null; }
    }

    private File copyAsset(String name) {
        File out = new File(getFilesDir(), name);
        if (!out.exists()) {
            try (InputStream in = getAssets().open(name);
                 FileOutputStream os = new FileOutputStream(out)) {
                byte[] buf = new byte[1<<16];
                int n;
                while ((n = in.read(buf)) > 0) os.write(buf, 0, n);
                os.flush();
            } catch (Exception e) { throw new RuntimeException(e); }
        }
        return out;
    }

    private File copyAssetOptional(String name) {
        try { return copyAsset(name); } catch (Exception e) { return null; }
    }
}
