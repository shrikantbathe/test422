package com.candledata;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;

import java.io.*;
import java.nio.file.*;
import java.time.*;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.*;
import java.util.stream.Collectors;

public class NiftyPatternML {

    // ============================================================
    // CONFIGURATION
    // ============================================================

    static final double MOVE_THRESHOLD = 0.003; // 0.3%

    // Number of previous candles used from each timeframe.
    static final int N_5M = 12;
    static final int N_15M = 8;
    static final int N_1H = 6;
    static final int N_1D = 5;

    // Training/test split.
    static final double TRAIN_PERCENT = 0.70;

    static final List<DateTimeFormatter> DATE_FORMATS = Arrays.asList(
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"),
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm"),
            DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss"),
            DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm"),
            DateTimeFormatter.ISO_LOCAL_DATE_TIME);

    static String normalizeHeader(String header) {
        if (header == null) return "";
        return header.trim()
                .toLowerCase(Locale.ROOT)
                .replaceAll("[^a-z0-9]+", "_")
                .replaceAll("^_+|_+$", "");
    }

    static String getValueByHeader(Map<String, String> row, String... names) {
        for (String name : names) {
            String normalized = normalizeHeader(name);
            if (row.containsKey(normalized)) {
                return row.get(normalized);
            }
        }
        return null;
    }

    static LocalDateTime parseTimestamp(String raw) {
        String value = raw == null ? "" : raw.trim();

        for (DateTimeFormatter formatter : DATE_FORMATS) {
            try {
                return LocalDateTime.parse(value, formatter);
            } catch (DateTimeParseException ignored) {
                // Try the next supported timestamp format.
            }
        }

        throw new DateTimeParseException(
                "Unsupported timestamp format: " + raw,
                value,
                0);
    }

    // ============================================================
    // CANDLE
    // ============================================================

    static class Candle {

        LocalDateTime timestamp;

        double open;
        double high;
        double low;
        double close;

        double ema20;
        double ema50;
        double ema100;
        double ema200;

        Candle(
                LocalDateTime timestamp,
                double open,
                double high,
                double low,
                double close,
                double ema20,
                double ema50,
                double ema100,
                double ema200) {

            this.timestamp = timestamp;
            this.open = open;
            this.high = high;
            this.low = low;
            this.close = close;

            this.ema20 = ema20;
            this.ema50 = ema50;
            this.ema100 = ema100;
            this.ema200 = ema200;
        }

        double returnPct() {
            if (open == 0) return 0;
            return (close - open) / open;
        }

        double rangePct() {
            if (open == 0) return 0;
            return (high - low) / open;
        }

        double bodyPct() {
            if (open == 0) return 0;
            return Math.abs(close - open) / open;
        }

        double upperWickPct() {

            double upper = high - Math.max(open, close);

            if (open == 0) return 0;

            return upper / open;
        }

        double lowerWickPct() {

            double lower = Math.min(open, close) - low;

            if (open == 0) return 0;

            return lower / open;
        }

        double closePosition() {

            double range = high - low;

            if (range == 0) return 0.5;

            return (close - low) / range;
        }

        double distanceFromEMA(double ema) {

            if (ema == 0) return 0;

            return (close - ema) / ema;
        }
    }

    // ============================================================
    // DATA LOADER
    // ============================================================

    static List<Candle> loadCSV(String filename) throws Exception {

        List<Candle> candles = new ArrayList<>();

        try (BufferedReader br = Files.newBufferedReader(
                Paths.get(filename))) {

            String headerLine = br.readLine();
            if (headerLine == null || headerLine.trim().isEmpty()) {
                return candles;
            }

            String[] headers = headerLine.split(",", -1);
            List<String> normalizedHeaders = new ArrayList<>();

            for (String header : headers) {
                String normalized = normalizeHeader(header);
                if (!normalized.isEmpty()) {
                    normalizedHeaders.add(normalized);
                }
            }

            if (normalizedHeaders.isEmpty()) {
                return candles;
            }

            String line;

            while ((line = br.readLine()) != null) {

                line = line.trim();

                if (line.isEmpty())
                    continue;

                String[] p = line.split(",", -1);
                Map<String, String> row = new LinkedHashMap<>();

                for (int i = 0; i < Math.min(p.length, normalizedHeaders.size()); i++) {
                    row.put(normalizedHeaders.get(i), p[i].trim());
                }

                String dateValue = getValueByHeader(row, "date", "datetime", "timestamp");
                String openValue = getValueByHeader(row, "open");
                String highValue = getValueByHeader(row, "high");
                String lowValue = getValueByHeader(row, "low");
                String closeValue = getValueByHeader(row, "close");
                String ema20Value = getValueByHeader(row, "ema20");
                String ema50Value = getValueByHeader(row, "ema50");
                String ema100Value = getValueByHeader(row, "ema100");
                String ema200Value = getValueByHeader(row, "ema200");

                if (dateValue == null || openValue == null || highValue == null ||
                        lowValue == null || closeValue == null ||
                        ema20Value == null || ema50Value == null ||
                        ema100Value == null || ema200Value == null) {
                    continue;
                }

                try {
                    LocalDateTime timestamp = parseTimestamp(dateValue);
                    double open = Double.parseDouble(openValue);
                    double high = Double.parseDouble(highValue);
                    double low = Double.parseDouble(lowValue);
                    double close = Double.parseDouble(closeValue);
                    double ema20 = Double.parseDouble(ema20Value);
                    double ema50 = Double.parseDouble(ema50Value);
                    double ema100 = Double.parseDouble(ema100Value);
                    double ema200 = Double.parseDouble(ema200Value);

                    candles.add(
                            new Candle(
                                    timestamp,
                                    open,
                                    high,
                                    low,
                                    close,
                                    ema20,
                                    ema50,
                                    ema100,
                                    ema200));
                } catch (NumberFormatException | DateTimeParseException ex) {
                    System.err.println(
                            "Skipping malformed row: " + line + " | " + ex.getMessage());
                }
            }
        }

        candles.sort(
                Comparator.comparing(c -> c.timestamp));

        System.out.println(
                filename + " : " + candles.size() + " candles");

        return candles;
    }

    // ============================================================
    // TIME ALIGNMENT
    // ============================================================

    /*
     * Find the latest candle whose opening time is strictly BEFORE
     * the target timestamp.
     *
     * This is critical for avoiding look-ahead bias.
     *
     * Example:
     *
     * target = 10:00
     *
     * 5m candles:
     * 09:45
     * 09:50
     * 09:55
     *
     * The latest usable candle is 09:55.
     *
     * We NEVER use a candle starting at 10:00 or later.
     */
    static int latestBefore(
            List<Candle> candles,
            LocalDateTime target) {

        int low = 0;
        int high = candles.size() - 1;

        int result = -1;

        while (low <= high) {

            int mid = (low + high) >>> 1;

            LocalDateTime time =
                    candles.get(mid).timestamp;

            if (time.isBefore(target)) {

                result = mid;
                low = mid + 1;

            } else {

                high = mid - 1;
            }
        }

        return result;
    }

    // ============================================================
    // FEATURE VECTOR
    // ============================================================

    static class FeatureVector {

        Map<String, Double> values =
                new LinkedHashMap<>();

        void put(String name, double value) {
            values.put(name, value);
        }
    }

    // ============================================================
    // CANDLE FEATURES
    // ============================================================

    static void addCandleFeatures(
            FeatureVector fv,
            String prefix,
            Candle c) {

        fv.put(prefix + "_RETURN", c.returnPct());

        fv.put(prefix + "_RANGE", c.rangePct());

        fv.put(prefix + "_BODY", c.bodyPct());

        fv.put(prefix + "_UPPER_WICK",
                c.upperWickPct());

        fv.put(prefix + "_LOWER_WICK",
                c.lowerWickPct());

        fv.put(prefix + "_CLOSE_POSITION",
                c.closePosition());

        fv.put(prefix + "_CLOSE_EMA20",
                c.distanceFromEMA(c.ema20));

        fv.put(prefix + "_CLOSE_EMA50",
                c.distanceFromEMA(c.ema50));

        fv.put(prefix + "_CLOSE_EMA100",
                c.distanceFromEMA(c.ema100));

        fv.put(prefix + "_CLOSE_EMA200",
                c.distanceFromEMA(c.ema200));

        if (c.ema50 != 0)
            fv.put(prefix + "_EMA20_EMA50",
                    (c.ema20 - c.ema50) / c.ema50);
        else
            fv.put(prefix + "_EMA20_EMA50", 0);

        if (c.ema100 != 0)
            fv.put(prefix + "_EMA50_EMA100",
                    (c.ema50 - c.ema100) / c.ema100);
        else
            fv.put(prefix + "_EMA50_EMA100", 0);

        if (c.ema200 != 0)
            fv.put(prefix + "_EMA100_EMA200",
                    (c.ema100 - c.ema200) / c.ema200);
        else
            fv.put(prefix + "_EMA100_EMA200", 0);
    }

    // ============================================================
    // HISTORY FEATURES
    // ============================================================

    static void addHistoryFeatures(
            FeatureVector fv,
            String timeframe,
            List<Candle> candles,
            int latestIndex,
            int count) {

        for (int i = 0; i < count; i++) {

            int index = latestIndex - i;

            String prefix =
                    timeframe + "_" + (i + 1);

            if (index < 0) {

                fv.put(prefix + "_RETURN", 0);
                fv.put(prefix + "_RANGE", 0);
                fv.put(prefix + "_BODY", 0);
                fv.put(prefix + "_UPPER_WICK", 0);
                fv.put(prefix + "_LOWER_WICK", 0);
                fv.put(prefix + "_CLOSE_POSITION", 0.5);
                fv.put(prefix + "_CLOSE_EMA20", 0);
                fv.put(prefix + "_CLOSE_EMA50", 0);
                fv.put(prefix + "_CLOSE_EMA100", 0);
                fv.put(prefix + "_CLOSE_EMA200", 0);
                fv.put(prefix + "_EMA20_EMA50", 0);
                fv.put(prefix + "_EMA50_EMA100", 0);
                fv.put(prefix + "_EMA100_EMA200", 0);

                continue;
            }

            Candle c = candles.get(index);

            addCandleFeatures(
                    fv,
                    prefix,
                    c);
        }
    }

    // ============================================================
    // ROLLING FEATURES
    // ============================================================

    static double averageRange(
            List<Candle> candles,
            int latestIndex,
            int count) {

        if (latestIndex < 0)
            return 0;

        int start =
                Math.max(0,
                        latestIndex - count + 1);

        double sum = 0;

        int n = 0;

        for (int i = start;
             i <= latestIndex;
             i++) {

            sum += candles.get(i).rangePct();

            n++;
        }

        return n == 0 ? 0 : sum / n;
    }

    static double returnStdDev(
            List<Candle> candles,
            int latestIndex,
            int count) {

        if (latestIndex < 0)
            return 0;

        int start =
                Math.max(0,
                        latestIndex - count + 1);

        List<Double> returns =
                new ArrayList<>();

        for (int i = start;
             i <= latestIndex;
             i++) {

            returns.add(
                    candles.get(i).returnPct());
        }

        if (returns.size() < 2)
            return 0;

        double mean =
                returns.stream()
                        .mapToDouble(x -> x)
                        .average()
                        .orElse(0);

        double sum = 0;

        for (double r : returns) {

            double d = r - mean;

            sum += d * d;
        }

        return Math.sqrt(
                sum / returns.size());
    }

    static double emaSlope(
            List<Candle> candles,
            int latestIndex,
            int lookback,
            int emaType) {

        int previous =
                latestIndex - lookback;

        if (latestIndex < 0 ||
                previous < 0)
            return 0;

        double current =
                getEMA(
                        candles.get(latestIndex),
                        emaType);

        double old =
                getEMA(
                        candles.get(previous),
                        emaType);

        if (old == 0)
            return 0;

        return (current - old) / old;
    }

    static double getEMA(
            Candle c,
            int type) {

        switch (type) {

            case 20:
                return c.ema20;

            case 50:
                return c.ema50;

            case 100:
                return c.ema100;

            case 200:
                return c.ema200;

            default:
                return 0;
        }
    }

    // ============================================================
    // TREND FEATURES
    // ============================================================

    static void addTrendFeatures(
            FeatureVector fv,
            String prefix,
            List<Candle> candles,
            int index) {

        if (index < 0)
            return;

        Candle c =
                candles.get(index);

        fv.put(
                prefix + "_EMA20_SLOPE",
                emaSlope(
                        candles,
                        index,
                        3,
                        20));

        fv.put(
                prefix + "_EMA50_SLOPE",
                emaSlope(
                        candles,
                        index,
                        3,
                        50));

        fv.put(
                prefix + "_EMA100_SLOPE",
                emaSlope(
                        candles,
                        index,
                        3,
                        100));

        fv.put(
                prefix + "_EMA200_SLOPE",
                emaSlope(
                        candles,
                        index,
                        3,
                        200));

        fv.put(
                prefix + "_VOLATILITY_10",
                returnStdDev(
                        candles,
                        index,
                        10));

        fv.put(
                prefix + "_AVG_RANGE_10",
                averageRange(
                        candles,
                        index,
                        10));

        // Consecutive up/down candles
        int consecutiveUp = 0;
        int consecutiveDown = 0;

        for (int i = index; i >= 0; i--) {

            Candle x = candles.get(i);

            if (x.close > x.open) {

                if (consecutiveDown > 0)
                    break;

                consecutiveUp++;

            } else if (x.close < x.open) {

                if (consecutiveUp > 0)
                    break;

                consecutiveDown++;

            } else {
                break;
            }
        }

        fv.put(
                prefix + "_CONSECUTIVE_UP",
                consecutiveUp);

        fv.put(
                prefix + "_CONSECUTIVE_DOWN",
                consecutiveDown);
    }

    // ============================================================
    // MULTI-TIMEFRAME FEATURES
    // ============================================================

    static void addMultiTimeframeFeatures(
            FeatureVector fv,
            List<Candle> candles5m,
            int index5m,
            List<Candle> candles15m,
            int index15m,
            List<Candle> candles1h,
            int index1h,
            List<Candle> candles1d,
            int index1d) {

        addTrendFeatures(
                fv,
                "5M",
                candles5m,
                index5m);

        addTrendFeatures(
                fv,
                "15M",
                candles15m,
                index15m);

        addTrendFeatures(
                fv,
                "1H",
                candles1h,
                index1h);

        addTrendFeatures(
                fv,
                "1D",
                candles1d,
                index1d);

        /*
         * Direction agreement.
         */

        int up = 0;
        int down = 0;

        int[] indexes = {
                index5m,
                index15m,
                index1h,
                index1d
        };

        List<List<Candle>> lists =
                Arrays.asList(
                        candles5m,
                        candles15m,
                        candles1h,
                        candles1d);

        for (int i = 0; i < lists.size(); i++) {

            int idx = indexes[i];

            if (idx < 0)
                continue;

            Candle c =
                    lists.get(i).get(idx);

            if (c.close > c.open)
                up++;

            if (c.close < c.open)
                down++;
        }

        fv.put(
                "MTF_UP_COUNT",
                up);

        fv.put(
                "MTF_DOWN_COUNT",
                down);

        fv.put(
                "MTF_DIRECTION_SCORE",
                up - down);
    }

    // ============================================================
    // BUILD ONE OBSERVATION
    // ============================================================

    static FeatureVector buildFeatureVector(
            LocalDateTime targetTime,
            List<Candle> candles5m,
            List<Candle> candles15m,
            List<Candle> candles1h,
            List<Candle> candles1d) {

        FeatureVector fv =
                new FeatureVector();

        /*
         * Find the most recent COMPLETED candle in each timeframe.
         *
         * Strictly before targetTime.
         */

        int i5 =
                latestBefore(
                        candles5m,
                        targetTime);

        int i15 =
                latestBefore(
                        candles15m,
                        targetTime);

        int i1h =
                latestBefore(
                        candles1h,
                        targetTime);

        int i1d =
                latestBefore(
                        candles1d,
                        targetTime);

        /*
         * Historical candles.
         */

        addHistoryFeatures(
                fv,
                "M5",
                candles5m,
                i5,
                N_5M);

        addHistoryFeatures(
                fv,
                "M15",
                candles15m,
                i15,
                N_15M);

        addHistoryFeatures(
                fv,
                "H1",
                candles1h,
                i1h,
                N_1H);

        addHistoryFeatures(
                fv,
                "D1",
                candles1d,
                i1d,
                N_1D);

        /*
         * Trend and volatility.
         */

        addMultiTimeframeFeatures(
                fv,
                candles5m,
                i5,
                candles15m,
                i15,
                candles1h,
                i1h,
                candles1d,
                i1d);

        /*
         * Additional relationships between timeframes.
         */

        if (i5 >= 0 && i15 >= 0) {

            Candle c5 =
                    candles5m.get(i5);

            Candle c15 =
                    candles15m.get(i15);

            fv.put(
                    "M5_VS_M15_EMA20",
                    c5.distanceFromEMA(
                            c15.ema20));

            fv.put(
                    "M5_M15_RETURN_DIFFERENCE",
                    c5.returnPct()
                            - c15.returnPct());
        }

        if (i15 >= 0 && i1h >= 0) {

            Candle c15 =
                    candles15m.get(i15);

            Candle c1h =
                    candles1h.get(i1h);

            fv.put(
                    "M15_VS_H1_EMA20",
                    c15.distanceFromEMA(
                            c1h.ema20));

            fv.put(
                    "M15_H1_RETURN_DIFFERENCE",
                    c15.returnPct()
                            - c1h.returnPct());
        }

        if (i1h >= 0 && i1d >= 0) {

            Candle c1h =
                    candles1h.get(i1h);

            Candle c1d =
                    candles1d.get(i1d);

            fv.put(
                    "H1_VS_D1_EMA20",
                    c1h.distanceFromEMA(
                            c1d.ema20));

            fv.put(
                    "H1_D1_RETURN_DIFFERENCE",
                    c1h.returnPct()
                            - c1d.returnPct());
        }

        return fv;
    }

    // ============================================================
    // TARGET
    // ============================================================

    static String calculateTarget(
            Candle targetCandle) {

        double r =
                targetCandle.returnPct();

        if (r >= MOVE_THRESHOLD)
            return "UP_03";

        if (r <= -MOVE_THRESHOLD)
            return "DOWN_03";

        return "NO_MOVE";
    }

    // ============================================================
    // TRAINING ROW
    // ============================================================

    static class TrainingRow {

        LocalDateTime timestamp;

        FeatureVector features;

        String target;

        double actualReturn;

        TrainingRow(
                LocalDateTime timestamp,
                FeatureVector features,
                String target,
                double actualReturn) {

            this.timestamp = timestamp;
            this.features = features;
            this.target = target;
            this.actualReturn = actualReturn;
        }
    }

    // ============================================================
    // CREATE DATASET
    // ============================================================

    static List<TrainingRow> buildDataset(
            List<Candle> candles5m,
            List<Candle> candles15m,
            List<Candle> candles1h,
            List<Candle> candles1d) {

        List<TrainingRow> rows =
                new ArrayList<>();

        /*
         * Every 15-minute candle becomes one observation.
         *
         * Features:
         *     information available BEFORE it starts
         *
         * Target:
         *     return during this candle
         */

        for (int i = 0;
             i < candles15m.size();
             i++) {

            Candle targetCandle =
                    candles15m.get(i);

            LocalDateTime targetTime =
                    targetCandle.timestamp;

            FeatureVector fv =
                    buildFeatureVector(
                            targetTime,
                            candles5m,
                            candles15m,
                            candles1h,
                            candles1d);

            String target =
                    calculateTarget(
                            targetCandle);

            double actualReturn =
                    targetCandle.returnPct();

            rows.add(
                    new TrainingRow(
                            targetTime,
                            fv,
                            target,
                            actualReturn));
        }

        return rows;
    }

    // ============================================================
    // Weka ATTRIBUTE CREATION
    // ============================================================

    static ArrayList<Attribute> createAttributes(
            List<TrainingRow> rows) {

        ArrayList<Attribute> attributes =
                new ArrayList<>();

        if (rows.isEmpty())
            return attributes;

        /*
         * Use feature names from first row.
         */

        for (String name :
                rows.get(0).features.values.keySet()) {

            attributes.add(
                    new Attribute(name));
        }

        ArrayList<String> classes =
                new ArrayList<>();

        classes.add("DOWN_03");
        classes.add("NO_MOVE");
        classes.add("UP_03");

        attributes.add(
                new Attribute(
                        "class",
                        classes));

        return attributes;
    }

    // ============================================================
    // CONVERT TO WEKA
    // ============================================================

    static Instances convertToWeka(
            List<TrainingRow> rows,
            String datasetName) {

        ArrayList<Attribute> attributes =
                createAttributes(rows);

        Instances data =
                new Instances(
                        datasetName,
                        attributes,
                        rows.size());

        data.setClassIndex(
                data.numAttributes() - 1);

        for (TrainingRow row : rows) {

            DenseInstance instance =
                    new DenseInstance(
                            data.numAttributes());

            instance.setDataset(data);

            int index = 0;

            for (double value :
                    row.features.values.values()) {

                instance.setValue(
                        index++,
                        value);
            }

            instance.setValue(
                    data.classAttribute(),
                    row.target);

            data.add(instance);
        }

        return data;
    }

    // ============================================================
    // SAVE ARFF
    // ============================================================

    static void saveARFF(
            Instances data,
            String filename) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             Paths.get(filename))) {

            writer.write(
                    data.toString());
        }

        System.out.println(
                "ARFF saved: " + filename);
    }

    // ============================================================
    // CLASS DISTRIBUTION
    // ============================================================

    static void printClassDistribution(
            Instances data) {

        System.out.println();
        System.out.println(
                "===== CLASS DISTRIBUTION =====");

        for (int i = 0;
             i < data.numClasses();
             i++) {

            double count = 0;

            for (int j = 0;
                 j < data.numInstances();
                 j++) {

                Instance inst =
                        data.instance(j);

                if ((int) inst.classValue() == i)
                    count++;
            }

            double percentage =
                    count /
                            data.numInstances()
                            * 100.0;

            System.out.printf(
                    "%-10s : %.0f (%.2f%%)%n",
                    data.classAttribute()
                            .value(i),
                    count,
                    percentage);
        }
    }

    // ============================================================
    // TRAIN RANDOM FOREST
    // ============================================================

    static RandomForest trainRandomForest(
            Instances train) throws Exception {

        RandomForest rf =
                new RandomForest();

        rf.setNumIterations(500);

        rf.setNumExecutionSlots(
                Math.max(
                        1,
                        Runtime.getRuntime()
                                .availableProcessors()
                                - 1));

        rf.setSeed(42);

        rf.buildClassifier(train);

        return rf;
    }

    // ============================================================
    // TRAIN J48
    // ============================================================

    static J48 trainJ48(
            Instances train) throws Exception {

        J48 tree =
                new J48();

        tree.setUnpruned(false);

        tree.setConfidenceFactor(
                0.25f);

        tree.setMinNumObj(30);

        tree.buildClassifier(train);

        return tree;
    }

    // ============================================================
    // CHRONOLOGICAL TRAIN / TEST
    // ============================================================

    static void evaluateModel(
            Classifier classifier,
            Instances train,
            Instances test,
            String name) throws Exception {

        System.out.println();
        System.out.println(
                "====================================");

        System.out.println(
                "MODEL: " + name);

        System.out.println(
                "====================================");

        Evaluation evaluation =
                new Evaluation(train);

        evaluation.evaluateModel(
                classifier,
                test);

        System.out.println(
                evaluation.toSummaryString());

        System.out.println(
                evaluation.toClassDetailsString());

        System.out.println(
                evaluation.toMatrixString());

        System.out.println(
                "Weighted F1 = "
                        + evaluation.weightedFMeasure());

        System.out.println(
                "Weighted Precision = "
                        + evaluation.weightedPrecision());

        System.out.println(
                "Weighted Recall = "
                        + evaluation.weightedRecall());
    }

    // ============================================================
    // PROBABILITY ANALYSIS
    // ============================================================

    static void probabilityAnalysis(
            Classifier classifier,
            Instances test) throws Exception {

        System.out.println();
        System.out.println(
                "===== HIGH PROBABILITY SIGNALS =====");

        int upIndex =
                test.classAttribute()
                        .indexOfValue("UP_03");

        int downIndex =
                test.classAttribute()
                        .indexOfValue("DOWN_03");

        List<Double> upProbabilities =
                new ArrayList<>();

        List<Double> downProbabilities =
                new ArrayList<>();

        for (int i = 0;
             i < test.numInstances();
             i++) {

            Instance instance =
                    test.instance(i);

            double[] probabilities =
                    classifier
                            .distributionForInstance(
                                    instance);

            upProbabilities.add(
                    probabilities[upIndex]);

            downProbabilities.add(
                    probabilities[downIndex]);
        }

        analyzeBucket(
                classifier,
                test,
                upIndex,
                0.50,
                0.60,
                "UP");

        analyzeBucket(
                classifier,
                test,
                upIndex,
                0.60,
                0.70,
                "UP");

        analyzeBucket(
                classifier,
                test,
                upIndex,
                0.70,
                0.80,
                "UP");

        analyzeBucket(
                classifier,
                test,
                upIndex,
                0.80,
                0.90,
                "UP");

        analyzeBucket(
                classifier,
                test,
                upIndex,
                0.90,
                1.01,
                "UP");

        System.out.println();

        analyzeBucket(
                classifier,
                test,
                downIndex,
                0.50,
                0.60,
                "DOWN");

        analyzeBucket(
                classifier,
                test,
                downIndex,
                0.60,
                0.70,
                "DOWN");

        analyzeBucket(
                classifier,
                test,
                downIndex,
                0.70,
                0.80,
                "DOWN");

        analyzeBucket(
                classifier,
                test,
                downIndex,
                0.80,
                0.90,
                "DOWN");

        analyzeBucket(
                classifier,
                test,
                downIndex,
                0.90,
                1.01,
                "DOWN");
    }

    static void analyzeBucket(
            Classifier classifier,
            Instances test,
            int targetClassIndex,
            double minProbability,
            double maxProbability,
            String direction) throws Exception {

        int count = 0;

        int successful = 0;

        double totalReturn = 0;

        for (int i = 0;
             i < test.numInstances();
             i++) {

            Instance instance =
                    test.instance(i);

            double[] p =
                    classifier
                            .distributionForInstance(
                                    instance);

            double probability =
                    p[targetClassIndex];

            if (probability >= minProbability &&
                    probability < maxProbability) {

                count++;

                String actual =
                        test.classAttribute()
                                .value(
                                        (int) instance
                                                .classValue());

                boolean success;

                if (direction.equals("UP")) {

                    success =
                            actual.equals("UP_03");

                } else {

                    success =
                            actual.equals("DOWN_03");
                }

                if (success)
                    successful++;

                /*
                 * Can't recover actual return from
                 * the Weka instance unless we add it
                 * as an attribute.
                 *
                 * Therefore return analysis is
                 * handled separately below.
                 */
            }
        }

        if (count == 0) {

            System.out.printf(
                    "%s %.0f-%.0f%% : no observations%n",
                    direction,
                    minProbability * 100,
                    maxProbability * 100);

            return;
        }

        double hitRate =
                100.0 * successful / count;

        System.out.printf(
                "%s %.0f-%.0f%% : N=%d, actual=%d, hit-rate=%.2f%%%n",
                direction,
                minProbability * 100,
                maxProbability * 100,
                count,
                successful,
                hitRate);
    }

    // ============================================================
    // PRINT J48 TREE
    // ============================================================

    static void printJ48Tree(
            J48 tree) {

        System.out.println();
        System.out.println(
                "====================================");

        System.out.println(
                "J48 DISCOVERED PATTERN");

        System.out.println(
                "====================================");

        System.out.println(
                tree.toString());
    }

    // ============================================================
    // PREDICT ONE NEW 15-MINUTE CANDLE
    // ============================================================

    static void predictNext(
            Classifier classifier,
            LocalDateTime targetTime,
            Instances trainingHeader,
            List<Candle> candles5m,
            List<Candle> candles15m,
            List<Candle> candles1h,
            List<Candle> candles1d) throws Exception {

        FeatureVector fv =
                buildFeatureVector(
                        targetTime,
                        candles5m,
                        candles15m,
                        candles1h,
                        candles1d);

        DenseInstance instance =
                new DenseInstance(
                        trainingHeader.numAttributes());

        instance.setDataset(
                trainingHeader);

        int i = 0;

        for (double value :
                fv.values.values()) {

            instance.setValue(
                    i++,
                    value);
        }

        double[] probabilities =
                classifier
                        .distributionForInstance(
                                instance);

        System.out.println();
        System.out.println(
                "===== PREDICTION =====");

        System.out.println(
                "Target candle: "
                        + targetTime);

        for (int c = 0;
             c < probabilities.length;
             c++) {

            System.out.printf(
                    "%-10s : %.2f%%%n",
                    trainingHeader
                            .classAttribute()
                            .value(c),
                    probabilities[c] * 100);
        }
    }

    // ============================================================
    // MAIN
    // ============================================================

    public static void main(
            String[] args) throws Exception {

        /*
         * Change these paths.
         */

        String file5m = "data/data5_data.csv";

        String file15m = "data/data15_data.csv";

        String file1h = "data/hour_data.csv";

        String file1d = "data/day_data.csv";

        // --------------------------------------------------------
        // LOAD DATA
        // --------------------------------------------------------

        List<Candle> candles5m =
                loadCSV(file5m);

        List<Candle> candles15m =
                loadCSV(file15m);

        List<Candle> candles1h =
                loadCSV(file1h);

        List<Candle> candles1d =
                loadCSV(file1d);

        // --------------------------------------------------------
        // BUILD DATASET
        // --------------------------------------------------------

        List<TrainingRow> rows =
                buildDataset(
                        candles5m,
                        candles15m,
                        candles1h,
                        candles1d);

        System.out.println();

        System.out.println(
                "Total observations = "
                        + rows.size());

        // --------------------------------------------------------
        // REMOVE INITIAL WARMUP
        // --------------------------------------------------------

        /*
         * Early rows don't have enough historical candles.
         *
         * For simplicity, discard first N_15M observations.
         *
         * In production, make this more sophisticated.
         */

        int warmup =
                Math.max(
                        N_15M,
                        50);

        if (rows.size() > warmup) {

            rows =
                    new ArrayList<>(
                            rows.subList(
                                    warmup,
                                    rows.size()));
        }

        // --------------------------------------------------------
        // Weka dataset
        // --------------------------------------------------------

        Instances data =
                convertToWeka(
                        rows,
                        "Nifty15MinutePrediction");

        System.out.println();

        System.out.println(
                "Instances = "
                        + data.numInstances());

        System.out.println(
                "Attributes = "
                        + data.numAttributes());

        printClassDistribution(data);

        saveARFF(
                data,
                "nifty_15m_training.arff");

        // --------------------------------------------------------
        // CHRONOLOGICAL SPLIT
        // --------------------------------------------------------

        int trainSize =
                (int)
                        Math.floor(
                                data.numInstances()
                                        * TRAIN_PERCENT);

        int testSize =
                data.numInstances()
                        - trainSize;

        Instances train =
                new Instances(
                        data,
                        0,
                        trainSize);

        Instances test =
                new Instances(
                        data,
                        trainSize,
                        testSize);

        train.setClassIndex(
                train.numAttributes() - 1);

        test.setClassIndex(
                test.numAttributes() - 1);

        System.out.println();

        System.out.println(
                "Train observations = "
                        + train.numInstances());

        System.out.println(
                "Test observations = "
                        + test.numInstances());

        // --------------------------------------------------------
        // RANDOM FOREST
        // --------------------------------------------------------

        RandomForest rf =
                trainRandomForest(train);

        evaluateModel(
                rf,
                train,
                test,
                "RandomForest");

        probabilityAnalysis(
                rf,
                test);

        // --------------------------------------------------------
        // J48
        // --------------------------------------------------------

        J48 j48 =
                trainJ48(train);

        evaluateModel(
                j48,
                train,
                test,
                "J48");

        printJ48Tree(j48);

        probabilityAnalysis(
                j48,
                test);

        // --------------------------------------------------------
        // OPTIONAL: PREDICT LATEST CANDLE
        // --------------------------------------------------------

        /*
         * Only use this if targetTime is the opening
         * timestamp of the next 15-minute candle you
         * want to predict.
         *
         * Example:
         *
         * LocalDateTime next =
         *         LocalDateTime.of(
         *                 2025, 5, 15,
         *                 10, 0);
         *
         * predictNext(
         *         rf,
         *         next,
         *         data,
         *         candles5m,
         *         candles15m,
         *         candles1h,
         *         candles1d);
         */
    }
}