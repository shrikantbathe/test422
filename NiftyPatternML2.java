import weka.classifiers.Classifier;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;

import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Calendar;
import java.util.Comparator;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;

/**
 * NiftyPatternML
 *
 * Machine-learning pattern discovery for NIFTY.
 *
 * Target:
 *
 *   UP       = next 15-minute candle Open -> Close >= +0.30%
 *   DOWN     = next 15-minute candle Open -> Close <= -0.30%
 *   NO_MOVE  = otherwise
 *
 * IMPORTANT:
 *
 * Every training row represents one 15-minute candle.
 *
 * Features are calculated ONLY from information that was
 * available before the target 15-minute candle started.
 *
 * CSV header required:
 *
 * date,open,high,low,close,ema20,ema50,ema100,ema200
 *
 * Expected date format:
 *
 * yyyy-MM-dd HH:mm:ss
 *
 * Example:
 *
 * 2024-01-01 09:15:00
 */
public class NiftyPatternML {

    // ============================================================
    // CONFIGURATION
    // ============================================================

    private static final double MOVE_THRESHOLD = 0.0030; // 0.30%

    private static final int FIVE_MIN_LOOKBACK = 12;
    private static final int FIFTEEN_MIN_LOOKBACK = 8;
    private static final int ONE_HOUR_LOOKBACK = 6;
    private static final int DAILY_LOOKBACK = 5;

    private static final double TRAIN_PERCENT = 0.80;

    private static final String DATE_FORMAT_STRING =
            "yyyy-MM-dd HH:mm:ss";

    private static final SimpleDateFormat DATE_FORMAT =
            new SimpleDateFormat(DATE_FORMAT_STRING);

    static {
        DATE_FORMAT.setLenient(false);
        DATE_FORMAT.setTimeZone(TimeZone.getTimeZone("Asia/Kolkata"));
    }

    // ============================================================
    // CANDLE
    // ============================================================

    static class Candle {

        Date date;

        double open;
        double high;
        double low;
        double close;

        double ema20;
        double ema50;
        double ema100;
        double ema200;

        Candle(
                Date date,
                double open,
                double high,
                double low,
                double close,
                double ema20,
                double ema50,
                double ema100,
                double ema200) {

            this.date = date;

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

            if (open == 0)
                return 0.0;

            return (close - open) / open;
        }

        double rangePct() {

            if (open == 0)
                return 0.0;

            return (high - low) / open;
        }

        double bodyPct() {

            if (open == 0)
                return 0.0;

            return Math.abs(close - open) / open;
        }

        double upperWickPct() {

            if (open == 0)
                return 0.0;

            double upper =
                    high - Math.max(open, close);

            return upper / open;
        }

        double lowerWickPct() {

            if (open == 0)
                return 0.0;

            double lower =
                    Math.min(open, close) - low;

            return lower / open;
        }

        double closePosition() {

            double range = high - low;

            if (range == 0)
                return 0.5;

            return (close - low) / range;
        }

        double priceVsEMA20() {

            if (ema20 == 0)
                return 0;

            return (close - ema20) / ema20;
        }

        double priceVsEMA50() {

            if (ema50 == 0)
                return 0;

            return (close - ema50) / ema50;
        }

        double priceVsEMA100() {

            if (ema100 == 0)
                return 0;

            return (close - ema100) / ema100;
        }

        double priceVsEMA200() {

            if (ema200 == 0)
                return 0;

            return (close - ema200) / ema200;
        }

        double ema20VsEMA50() {

            if (ema50 == 0)
                return 0;

            return (ema20 - ema50) / ema50;
        }

        double ema50VsEMA100() {

            if (ema100 == 0)
                return 0;

            return (ema50 - ema100) / ema100;
        }

        double ema100VsEMA200() {

            if (ema200 == 0)
                return 0;

            return (ema100 - ema200) / ema200;
        }
    }

    // ============================================================
    // LOAD CSV
    // ============================================================

    static List<Candle> loadCSV(String filename)
            throws Exception {

        List<Candle> candles =
                new ArrayList<>();

        BufferedReader br =
                new BufferedReader(
                        new FileReader(filename)
                );

        String header = br.readLine();

        if (header == null) {

            br.close();

            throw new IOException(
                    "CSV file is empty: " +
                    filename
            );
        }

        String expectedHeader =
                "date,open,high,low,close,ema20,ema50,ema100,ema200";

        if (!header.trim().equalsIgnoreCase(expectedHeader)) {

            br.close();

            throw new IOException(
                    "\nInvalid CSV header in: " +
                    filename +
                    "\nExpected:\n" +
                    expectedHeader +
                    "\nFound:\n" +
                    header
            );
        }

        String line;

        int lineNumber = 1;

        while ((line = br.readLine()) != null) {

            lineNumber++;

            if (line.trim().isEmpty())
                continue;

            String[] p =
                    line.split(",");

            if (p.length != 9) {

                System.err.println(
                        "Skipping invalid row " +
                        lineNumber +
                        " in " +
                        filename
                );

                continue;
            }

            try {

                Date date =
                        DATE_FORMAT.parse(
                                p[0].trim()
                        );

                double open =
                        Double.parseDouble(
                                p[1].trim()
                        );

                double high =
                        Double.parseDouble(
                                p[2].trim()
                        );

                double low =
                        Double.parseDouble(
                                p[3].trim()
                        );

                double close =
                        Double.parseDouble(
                                p[4].trim()
                        );

                double ema20 =
                        Double.parseDouble(
                                p[5].trim()
                        );

                double ema50 =
                        Double.parseDouble(
                                p[6].trim()
                        );

                double ema100 =
                        Double.parseDouble(
                                p[7].trim()
                        );

                double ema200 =
                        Double.parseDouble(
                                p[8].trim()
                        );

                Candle candle =
                        new Candle(
                                date,
                                open,
                                high,
                                low,
                                close,
                                ema20,
                                ema50,
                                ema100,
                                ema200
                        );

                candles.add(candle);

            } catch (Exception e) {

                System.err.println(
                        "Skipping invalid row " +
                        lineNumber +
                        " in " +
                        filename +
                        ": " +
                        e.getMessage()
                );
            }
        }

        br.close();

        candles.sort(
                Comparator.comparing(
                        c -> c.date
                )
        );

        System.out.println(
                filename +
                " -> " +
                candles.size() +
                " candles loaded."
        );

        return candles;
    }

    // ============================================================
    // CANDLE END TIME
    // ============================================================

    /**
     * Returns the theoretical end time of a candle.
     *
     * For example:
     *
     * 5-minute:
     * 09:15 -> 09:20
     *
     * 15-minute:
     * 09:15 -> 09:30
     *
     * 1-hour:
     * 09:15 -> 10:15
     *
     * Daily:
     * We use the next calendar day at midnight as a conservative
     * representation of daily candle completion.
     */
    static Date candleEndTime(
            Date start,
            int timeframeMinutes) {

        Calendar cal =
                Calendar.getInstance(
                        TimeZone.getTimeZone(
                                "Asia/Kolkata"
                        )
                );

        cal.setTime(start);

        if (timeframeMinutes == 0) {

            // Daily candle
            cal.add(
                    Calendar.DAY_OF_MONTH,
                    1
            );

        } else {

            cal.add(
                    Calendar.MINUTE,
                    timeframeMinutes
            );
        }

        return cal.getTime();
    }

    // ============================================================
    // FIND LAST COMPLETED CANDLE
    // ============================================================

    /**
     * Finds the latest candle whose END TIME is <= target time.
     *
     * This is critical for avoiding look-ahead bias.
     */
    static int findLastCompletedCandleIndex(
            List<Candle> candles,
            Date targetTime,
            int timeframeMinutes) {

        int low = 0;

        int high =
                candles.size() - 1;

        int result = -1;

        while (low <= high) {

            int mid =
                    (low + high) >>> 1;

            Candle candle =
                    candles.get(mid);

            Date end =
                    candleEndTime(
                            candle.date,
                            timeframeMinutes
                    );

            if (!end.after(targetTime)) {

                result = mid;

                low = mid + 1;

            } else {

                high = mid - 1;
            }
        }

        return result;
    }

    // ============================================================
    // EMA SLOPE
    // ============================================================

    static double ema20Slope(
            List<Candle> candles,
            int index,
            int periods) {

        if (index < periods)
            return 0;

        double current =
                candles.get(index).ema20;

        double previous =
                candles.get(
                        index - periods
                ).ema20;

        if (previous == 0)
            return 0;

        return (current - previous) /
                previous;
    }

    // ============================================================
    // VOLATILITY
    // ============================================================

    static double volatility(
            List<Candle> candles,
            int endIndex,
            int lookback) {

        if (endIndex < lookback - 1)
            return 0;

        double[] values =
                new double[lookback];

        for (int i = 0;
             i < lookback;
             i++) {

            int index =
                    endIndex - i;

            values[i] =
                    candles
                            .get(index)
                            .returnPct();
        }

        double mean = 0;

        for (double value : values)
            mean += value;

        mean /= lookback;

        double variance = 0;

        for (double value : values) {

            double difference =
                    value - mean;

            variance +=
                    difference *
                    difference;
        }

        variance /= lookback;

        return Math.sqrt(variance);
    }

    // ============================================================
    // AVERAGE RANGE
    // ============================================================

    static double averageRange(
            List<Candle> candles,
            int endIndex,
            int lookback) {

        if (endIndex < lookback - 1)
            return 0;

        double sum = 0;

        for (int i = 0;
             i < lookback;
             i++) {

            Candle c =
                    candles.get(
                            endIndex - i
                    );

            sum += c.rangePct();
        }

        return sum / lookback;
    }

    // ============================================================
    // CONSECUTIVE UP CANDLES
    // ============================================================

    static int consecutiveUp(
            List<Candle> candles,
            int endIndex,
            int maximum) {

        int count = 0;

        for (int i = endIndex;
             i >= 0 && count < maximum;
             i--) {

            if (candles.get(i).close >
                    candles.get(i).open) {

                count++;

            } else {

                break;
            }
        }

        return count;
    }

    // ============================================================
    // CONSECUTIVE DOWN CANDLES
    // ============================================================

    static int consecutiveDown(
            List<Candle> candles,
            int endIndex,
            int maximum) {

        int count = 0;

        for (int i = endIndex;
             i >= 0 && count < maximum;
             i--) {

            if (candles.get(i).close <
                    candles.get(i).open) {

                count++;

            } else {

                break;
            }
        }

        return count;
    }

    // ============================================================
    // ADD BASIC CANDLE FEATURES
    // ============================================================

    static void addCandleFeatures(
            List<Double> features,
            Candle candle) {

        features.add(
                candle.returnPct()
        );

        features.add(
                candle.rangePct()
        );

        features.add(
                candle.bodyPct()
        );

        features.add(
                candle.upperWickPct()
        );

        features.add(
                candle.lowerWickPct()
        );

        features.add(
                candle.closePosition()
        );
    }

    // ============================================================
    // ADD EMA FEATURES
    // ============================================================

    static void addEMAFeatures(
            List<Double> features,
            Candle candle) {

        features.add(
                candle.priceVsEMA20()
        );

        features.add(
                candle.priceVsEMA50()
        );

        features.add(
                candle.priceVsEMA100()
        );

        features.add(
                candle.priceVsEMA200()
        );

        features.add(
                candle.ema20VsEMA50()
        );

        features.add(
                candle.ema50VsEMA100()
        );

        features.add(
                candle.ema100VsEMA200()
        );
    }

    // ============================================================
    // ADD TIMEFRAME FEATURES
    // ============================================================

    static void addTimeframeFeatures(
            List<Double> features,
            List<Candle> candles,
            int index,
            int lookback) {

        for (int i = 0;
             i < lookback;
             i++) {

            Candle candle =
                    candles.get(
                            index - i
                    );

            addCandleFeatures(
                    features,
                    candle
            );
        }

        Candle current =
                candles.get(index);

        addEMAFeatures(
                features,
                current
        );

        features.add(
                ema20Slope(
                        candles,
                        index,
                        3
                )
        );

        features.add(
                volatility(
                        candles,
                        index,
                        Math.min(
                                6,
                                lookback
                        )
                )
        );

        features.add(
                averageRange(
                        candles,
                        index,
                        Math.min(
                                6,
                                lookback
                        )
                )
        );

        features.add(
                consecutiveUp(
                        candles,
                        index,
                        Math.min(
                                5,
                                lookback
                        )
                )
        );

        features.add(
                consecutiveDown(
                        candles,
                        index,
                        Math.min(
                                5,
                                lookback
                        )
                )
        );
    }

    // ============================================================
    // CREATE FEATURE VECTOR
    // ============================================================

    static List<Double> createFeatures(
            Date targetStartTime,
            List<Candle> fiveMin,
            List<Candle> fifteenMin,
            List<Candle> oneHour,
            List<Candle> daily) {

        List<Double> features =
                new ArrayList<>();

        // --------------------------------------------------------
        // 5 MINUTE
        // --------------------------------------------------------

        int fiveIndex =
                findLastCompletedCandleIndex(
                        fiveMin,
                        targetStartTime,
                        5
                );

        if (fiveIndex <
                FIVE_MIN_LOOKBACK - 1) {

            return null;
        }

        addTimeframeFeatures(
                features,
                fiveMin,
                fiveIndex,
                FIVE_MIN_LOOKBACK
        );

        // --------------------------------------------------------
        // 15 MINUTE
        // --------------------------------------------------------

        int fifteenIndex =
                findLastCompletedCandleIndex(
                        fifteenMin,
                        targetStartTime,
                        15
                );

        if (fifteenIndex <
                FIFTEEN_MIN_LOOKBACK - 1) {

            return null;
        }

        addTimeframeFeatures(
                features,
                fifteenMin,
                fifteenIndex,
                FIFTEEN_MIN_LOOKBACK
        );

        // --------------------------------------------------------
        // 1 HOUR
        // --------------------------------------------------------

        int hourIndex =
                findLastCompletedCandleIndex(
                        oneHour,
                        targetStartTime,
                        60
                );

        if (hourIndex <
                ONE_HOUR_LOOKBACK - 1) {

            return null;
        }

        addTimeframeFeatures(
                features,
                oneHour,
                hourIndex,
                ONE_HOUR_LOOKBACK
        );

        // --------------------------------------------------------
        // DAILY
        // --------------------------------------------------------

        int dailyIndex =
                findLastCompletedCandleIndex(
                        daily,
                        targetStartTime,
                        0
                );

        if (dailyIndex <
                DAILY_LOOKBACK - 1) {

            return null;
        }

        addTimeframeFeatures(
                features,
                daily,
                dailyIndex,
                DAILY_LOOKBACK
        );

        // --------------------------------------------------------
        // MULTI-TIMEFRAME RELATIONSHIPS
        // --------------------------------------------------------

        Candle five =
                fiveMin.get(fiveIndex);

        Candle fifteen =
                fifteenMin.get(fifteenIndex);

        Candle hour =
                oneHour.get(hourIndex);

        Candle day =
                daily.get(dailyIndex);

        // Direction alignment

        features.add(
                Math.signum(
                        five.returnPct()
                ) *
                Math.signum(
                        fifteen.returnPct()
                )
        );

        features.add(
                Math.signum(
                        fifteen.returnPct()
                ) *
                Math.signum(
                        hour.returnPct()
                )
        );

        features.add(
                Math.signum(
                        hour.returnPct()
                ) *
                Math.signum(
                        day.returnPct()
                )
        );

        // EMA alignment

        features.add(
                Math.signum(
                        five.ema20VsEMA50()
                ) *
                Math.signum(
                        fifteen.ema20VsEMA50()
                )
        );

        features.add(
                Math.signum(
                        fifteen.ema20VsEMA50()
                ) *
                Math.signum(
                        hour.ema20VsEMA50()
                )
        );

        features.add(
                Math.signum(
                        hour.ema20VsEMA50()
                ) *
                Math.signum(
                        day.ema20VsEMA50()
                )
        );

        // Multi-timeframe returns

        features.add(
                five.returnPct()
        );

        features.add(
                fifteen.returnPct()
        );

        features.add(
                hour.returnPct()
        );

        features.add(
                day.returnPct()
        );

        return features;
    }

    // ============================================================
    // TARGET CLASS
    // ============================================================

    static String targetClass(
            Candle target) {

        double returnValue =
                target.returnPct();

        if (returnValue >=
                MOVE_THRESHOLD) {

            return "UP";
        }

        if (returnValue <=
                -MOVE_THRESHOLD) {

            return "DOWN";
        }

        return "NO_MOVE";
    }

    // ============================================================
    // CREATE Weka ATTRIBUTES
    // ============================================================

    static ArrayList<Attribute>
    createAttributes() {

        ArrayList<Attribute> attributes =
                new ArrayList<>();

        // --------------------------------------------------------
        // 5 MIN
        // --------------------------------------------------------

        addTimeframeAttributes(
                attributes,
                "5m",
                FIVE_MIN_LOOKBACK
        );

        // --------------------------------------------------------
        // 15 MIN
        // --------------------------------------------------------

        addTimeframeAttributes(
                attributes,
                "15m",
                FIFTEEN_MIN_LOOKBACK
        );

        // --------------------------------------------------------
        // 1 HOUR
        // --------------------------------------------------------

        addTimeframeAttributes(
                attributes,
                "1h",
                ONE_HOUR_LOOKBACK
        );

        // --------------------------------------------------------
        // DAILY
        // --------------------------------------------------------

        addTimeframeAttributes(
                attributes,
                "1D",
                DAILY_LOOKBACK
        );

        // --------------------------------------------------------
        // MULTI-TIMEFRAME
        // --------------------------------------------------------

        attributes.add(
                new Attribute(
                        "5m_15m_alignment"
                )
        );

        attributes.add(
                new Attribute(
                        "15m_1h_alignment"
                )
        );

        attributes.add(
                new Attribute(
                        "1h_1D_alignment"
                )
        );

        attributes.add(
                new Attribute(
                        "5m_15m_EMA_alignment"
                )
        );

        attributes.add(
                new Attribute(
                        "15m_1h_EMA_alignment"
                )
        );

        attributes.add(
                new Attribute(
                        "1h_1D_EMA_alignment"
                )
        );

        attributes.add(
                new Attribute(
                        "5m_return_current"
                )
        );

        attributes.add(
                new Attribute(
                        "15m_return_current"
                )
        );

        attributes.add(
                new Attribute(
                        "1h_return_current"
                )
        );

        attributes.add(
                new Attribute(
                        "1D_return_current"
                )
        );

        // --------------------------------------------------------
        // CLASS
        // --------------------------------------------------------

        ArrayList<String> classValues =
                new ArrayList<>(
                        Arrays.asList(
                                "UP",
                                "DOWN",
                                "NO_MOVE"
                        )
                );

        attributes.add(
                new Attribute(
                        "class",
                        classValues
                )
        );

        return attributes;
    }

    // ============================================================
    // TIMEFRAME ATTRIBUTE CREATOR
    // ============================================================

    static void addTimeframeAttributes(
            ArrayList<Attribute> attributes,
            String prefix,
            int lookback) {

        for (int i = 1;
             i <= lookback;
             i++) {

            attributes.add(
                    new Attribute(
                            prefix +
                            "_" +
                            i +
                            "_return"
                    )
            );

            attributes.add(
                    new Attribute(
                            prefix +
                            "_" +
                            i +
                            "_range"
                    )
            );

            attributes.add(
                    new Attribute(
                            prefix +
                            "_" +
                            i +
                            "_body"
                    )
            );

            attributes.add(
                    new Attribute(
                            prefix +
                            "_" +
                            i +
                            "_upperWick"
                    )
            );

            attributes.add(
                    new Attribute(
                            prefix +
                            "_" +
                            i +
                            "_lowerWick"
                    )
            );

            attributes.add(
                    new Attribute(
                            prefix +
                            "_" +
                            i +
                            "_closePosition"
                    )
            );
        }

        attributes.add(
                new Attribute(
                        prefix +
                        "_priceEMA20"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_priceEMA50"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_priceEMA100"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_priceEMA200"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_EMA20_EMA50"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_EMA50_EMA100"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_EMA100_EMA200"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_EMA20_slope"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_volatility"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_averageRange"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_consecutiveUp"
                )
        );

        attributes.add(
                new Attribute(
                        prefix +
                        "_consecutiveDown"
                )
        );
    }

    // ============================================================
    // CREATE DATASET
    // ============================================================

    static Instances createDataset(
            List<Candle> fiveMin,
            List<Candle> fifteenMin,
            List<Candle> oneHour,
            List<Candle> daily) {

        ArrayList<Attribute> attributes =
                createAttributes();

        Instances dataset =
                new Instances(
                        "Nifty15MinutePattern",
                        attributes,
                        10000
                );

        dataset.setClassIndex(
                dataset.numAttributes() - 1
        );

        /*
         * Each completed 15-minute candle is one
         * prediction target.
         */

        for (int i = 0;
             i < fifteenMin.size();
             i++) {

            Candle target =
                    fifteenMin.get(i);

            Date targetStart =
                    target.date;

            /*
             * Features must come BEFORE targetStart.
             */

            List<Double> features =
                    createFeatures(
                            targetStart,
                            fiveMin,
                            fifteenMin,
                            oneHour,
                            daily
                    );

            if (features == null)
                continue;

            if (features.size() !=
                    dataset.numAttributes() - 1) {

                System.err.println(
                        "Feature count mismatch at " +
                        DATE_FORMAT.format(
                                targetStart
                        ) +
                        ". Expected " +
                        (dataset.numAttributes() - 1) +
                        " but got " +
                        features.size()
                );

                continue;
            }

            double[] values =
                    new double[
                            dataset.numAttributes()
                    ];

            for (int j = 0;
                 j < features.size();
                 j++) {

                values[j] =
                        features.get(j);
            }

            Attribute classAttribute =
                    dataset.classAttribute();

            values[
                    dataset.classIndex()
            ] =
                    classAttribute.indexOfValue(
                            targetClass(target)
                    );

            Instance instance =
                    new DenseInstance(
                            1.0,
                            values
                    );

            dataset.add(instance);
        }

        return dataset;
    }

    // ============================================================
    // CLASS DISTRIBUTION
    // ============================================================

    static void printClassDistribution(
            Instances dataset) {

        int up = 0;
        int down = 0;
        int noMove = 0;

        for (int i = 0;
             i < dataset.numInstances();
             i++) {

            String cls =
                    dataset.instance(i)
                            .stringValue(
                                    dataset.classIndex()
                            );

            if (cls.equals("UP"))
                up++;

            else if (cls.equals("DOWN"))
                down++;

            else
                noMove++;
        }

        System.out.println();
        System.out.println(
                "========== CLASS DISTRIBUTION =========="
        );

        System.out.println(
                "UP       : " +
                up +
                " (" +
                percentage(
                        up,
                        dataset.numInstances()
                ) +
                ")"
        );

        System.out.println(
                "DOWN     : " +
                down +
                " (" +
                percentage(
                        down,
                        dataset.numInstances()
                ) +
                ")"
        );

        System.out.println(
                "NO_MOVE  : " +
                noMove +
                " (" +
                percentage(
                        noMove,
                        dataset.numInstances()
                ) +
                ")"
        );
    }

    static String percentage(
            int value,
            int total) {

        if (total == 0)
            return "0.00%";

        return String.format(
                Locale.US,
                "%.2f%%",
                100.0 *
                value /
                total
        );
    }

    // ============================================================
    // SAVE ARFF
    // ============================================================

    static void saveARFF(
            Instances dataset,
            String filename)
            throws Exception {

        FileWriter writer =
                new FileWriter(filename);

        writer.write(
                dataset.toString()
        );

        writer.close();

        System.out.println(
                "\nARFF saved to: " +
                filename
        );
    }

    // ============================================================
    // TRAIN J48
    // ============================================================

    static J48 trainJ48(
            Instances train)
            throws Exception {

        J48 tree =
                new J48();

        /*
         * Pruned tree.
         *
         * Lower minNumObj prevents the tree from
         * creating extremely specific rules.
         */

        tree.setUnpruned(false);

        tree.setConfidenceFactor(
                0.25f
        );

        tree.setMinNumObj(
                50
        );

        tree.buildClassifier(train);

        System.out.println();
        System.out.println(
                "========== J48 MODEL =========="
        );

        System.out.println(
                tree.toString()
        );

        return tree;
    }

    // ============================================================
    // TRAIN RANDOM FOREST
    // ============================================================

    static RandomForest trainRandomForest(
            Instances train)
            throws Exception {

        RandomForest forest =
                new RandomForest();

        forest.setNumIterations(
                300
        );

        forest.setMaxDepth(
                15
        );

        forest.setNumExecutionSlots(
                Runtime.getRuntime()
                        .availableProcessors()
        );

        forest.buildClassifier(train);

        System.out.println();
        System.out.println(
                "========== RANDOM FOREST =========="
        );

        System.out.println(
                forest.toString()
        );

        return forest;
    }

    // ============================================================
    // EVALUATE MODEL
    // ============================================================

    static void evaluate(
            Classifier classifier,
            Instances test)
            throws Exception {

        int total = 0;

        int correct = 0;

        int predictedUP = 0;
        int predictedDOWN = 0;
        int predictedNoMove = 0;

        int actualUP = 0;
        int actualDOWN = 0;
        int actualNoMove = 0;

        int correctUP = 0;
        int correctDOWN = 0;
        int correctNoMove = 0;

        /*
         * Probability threshold analysis.
         */

        int highProbabilityUP = 0;
        int highProbabilityUPCorrect = 0;

        int highProbabilityDOWN = 0;
        int highProbabilityDOWNCorrect = 0;

        for (int i = 0;
             i < test.numInstances();
             i++) {

            Instance instance =
                    test.instance(i);

            double prediction =
                    classifier.classifyInstance(
                            instance
                    );

            double[] probabilities =
                    classifier.distributionForInstance(
                            instance
                    );

            String predicted =
                    test.classAttribute()
                            .value(
                                    (int) prediction
                            );

            String actual =
                    instance.stringValue(
                            test.classIndex()
                    );

            total++;

            if (predicted.equals(actual))
                correct++;

            // ----------------------------------------------------
            // Predicted counts
            // ----------------------------------------------------

            if (predicted.equals("UP"))
                predictedUP++;

            else if (predicted.equals("DOWN"))
                predictedDOWN++;

            else
                predictedNoMove++;

            // ----------------------------------------------------
            // Actual counts
            // ----------------------------------------------------

            if (actual.equals("UP"))
                actualUP++;

            else if (actual.equals("DOWN"))
                actualDOWN++;

            else
                actualNoMove++;

            // ----------------------------------------------------
            // Correct counts
            // ----------------------------------------------------

            if (predicted.equals("UP")
                    && actual.equals("UP"))
                correctUP++;

            if (predicted.equals("DOWN")
                    && actual.equals("DOWN"))
                correctDOWN++;

            if (predicted.equals("NO_MOVE")
                    && actual.equals("NO_MOVE"))
                correctNoMove++;

            // ----------------------------------------------------
            // Probability analysis
            // ----------------------------------------------------

            int upIndex =
                    test.classAttribute()
                            .indexOfValue("UP");

            int downIndex =
                    test.classAttribute()
                            .indexOfValue("DOWN");

            double upProbability =
                    probabilities[upIndex];

            double downProbability =
                    probabilities[downIndex];

            /*
             * 70% probability threshold.
             */

            if (upProbability >= 0.70) {

                highProbabilityUP++;

                if (actual.equals("UP"))
                    highProbabilityUPCorrect++;
            }

            if (downProbability >= 0.70) {

                highProbabilityDOWN++;

                if (actual.equals("DOWN"))
                    highProbabilityDOWNCorrect++;
            }
        }

        // ========================================================
        // PRINT RESULTS
        // ========================================================

        System.out.println();

        System.out.println(
                "Total test examples = " +
                total
        );

        System.out.println(
                "Accuracy = " +
                formatPercent(
                        (double) correct /
                                total
                )
        );

        System.out.println();

        System.out.println(
                "Predicted UP = " +
                predictedUP
        );

        System.out.println(
                "Predicted DOWN = " +
                predictedDOWN
        );

        System.out.println(
                "Predicted NO_MOVE = " +
                predictedNoMove
        );

        System.out.println();

        System.out.println(
                "Actual UP = " +
                actualUP
        );

        System.out.println(
                "Actual DOWN = " +
                actualDOWN
        );

        System.out.println(
                "Actual NO_MOVE = " +
                actualNoMove
        );

        System.out.println();

        if (predictedUP > 0) {

            System.out.println(
                    "UP precision = " +
                    formatPercent(
                            (double) correctUP /
                                    predictedUP
                    )
            );
        }

        if (predictedDOWN > 0) {

            System.out.println(
                    "DOWN precision = " +
                    formatPercent(
                            (double) correctDOWN /
                                    predictedDOWN
                    )
            );
        }

        if (predictedNoMove > 0) {

            System.out.println(
                    "NO_MOVE precision = " +
                    formatPercent(
                            (double) correctNoMove /
                                    predictedNoMove
                    )
            );
        }

        // ========================================================
        // HIGH PROBABILITY RESULTS
        // ========================================================

        System.out.println();

        System.out.println(
                "========== >= 70% PROBABILITY =========="
        );

        if (highProbabilityUP > 0) {

            System.out.println(
                    "UP signals >= 70% = " +
                    highProbabilityUP
            );

            System.out.println(
                    "UP hit rate = " +
                    formatPercent(
                            (double)
                                    highProbabilityUPCorrect /
                                    highProbabilityUP
                    )
            );

        } else {

            System.out.println(
                    "No UP signals >= 70%"
            );
        }

        if (highProbabilityDOWN > 0) {

            System.out.println(
                    "DOWN signals >= 70% = " +
                    highProbabilityDOWN
            );

            System.out.println(
                    "DOWN hit rate = " +
                    formatPercent(
                            (double)
                                    highProbabilityDOWNCorrect /
                                    highProbabilityDOWN
                    )
            );

        } else {

            System.out.println(
                    "No DOWN signals >= 70%"
            );
        }
    }

    // ============================================================
    // FORMAT PERCENT
    // ============================================================

    static String formatPercent(
            double value) {

        return String.format(
                Locale.US,
                "%.2f%%",
                value * 100.0
        );
    }

    // ============================================================
    // PREDICT ONE INSTANCE
    // ============================================================

    static void predict(
            Classifier classifier,
            Instance instance,
            Instances dataset)
            throws Exception {

        double prediction =
                classifier.classifyInstance(
                        instance
                );

        double[] probabilities =
                classifier.distributionForInstance(
                        instance
                );

        String predictedClass =
                dataset.classAttribute()
                        .value(
                                (int) prediction
                        );

        int upIndex =
                dataset.classAttribute()
                        .indexOfValue("UP");

        int downIndex =
                dataset.classAttribute()
                        .indexOfValue("DOWN");

        int noMoveIndex =
                dataset.classAttribute()
                        .indexOfValue("NO_MOVE");

        System.out.println();

        System.out.println(
                "========== PREDICTION =========="
        );

        System.out.println(
                "Prediction = " +
                predictedClass
        );

        System.out.println(
                "UP probability = " +
                formatPercent(
                        probabilities[upIndex]
                )
        );

        System.out.println(
                "DOWN probability = " +
                formatPercent(
                        probabilities[downIndex]
                )
        );

        System.out.println(
                "NO_MOVE probability = " +
                formatPercent(
                        probabilities[noMoveIndex]
                )
        );
    }

    // ============================================================
    // MAIN
    // ============================================================

    public static void main(
            String[] args)
            throws Exception {

        // ========================================================
        // CSV FILES
        // ========================================================

        String fiveMinFile =
                "NIFTY_5MIN.csv";

        String fifteenMinFile =
                "NIFTY_15MIN.csv";

        String oneHourFile =
                "NIFTY_1HOUR.csv";

        String dailyFile =
                "NIFTY_1DAY.csv";

        // ========================================================
        // LOAD DATA
        // ========================================================

        System.out.println(
                "=========================================="
        );

        System.out.println(
                "        NIFTY PATTERN ML"
        );

        System.out.println(
                "=========================================="
        );

        System.out.println();

        List<Candle> fiveMin =
                loadCSV(
                        fiveMinFile
                );

        List<Candle> fifteenMin =
                loadCSV(
                        fifteenMinFile
                );

        List<Candle> oneHour =
                loadCSV(
                        oneHourFile
                );

        List<Candle> daily =
                loadCSV(
                        dailyFile
                );

        // ========================================================
        // CREATE DATASET
        // ========================================================

        System.out.println();

        System.out.println(
                "Creating machine-learning dataset..."
        );

        Instances dataset =
                createDataset(
                        fiveMin,
                        fifteenMin,
                        oneHour,
                        daily
                );

        System.out.println();

        System.out.println(
                "Total examples = " +
                dataset.numInstances()
        );

        System.out.println(
                "Total attributes = " +
                dataset.numAttributes()
        );

        System.out.println(
                "Total features = " +
                (dataset.numAttributes() - 1)
        );

        printClassDistribution(
                dataset
        );

        // ========================================================
        // SAVE ARFF
        // ========================================================

        saveARFF(
                dataset,
                "nifty_pattern.arff"
        );

        // ========================================================
        // CHRONOLOGICAL TRAIN / TEST SPLIT
        // ========================================================

        int splitIndex =
                (int)
                        (
                                dataset.numInstances()
                                        *
                                TRAIN_PERCENT
                        );

        Instances train =
                new Instances(
                        dataset,
                        0,
                        splitIndex
                );

        Instances test =
                new Instances(
                        dataset,
                        splitIndex,
                        dataset.numInstances()
                                - splitIndex
                );

        train.setClassIndex(
                train.numAttributes() - 1
        );

        test.setClassIndex(
                test.numAttributes() - 1
        );

        System.out.println();

        System.out.println(
                "========== DATA SPLIT =========="
        );

        System.out.println(
                "Training examples = " +
                train.numInstances()
        );

        System.out.println(
                "Testing examples = " +
                test.numInstances()
        );

        // ========================================================
        // J48
        // ========================================================

        J48 j48 =
                trainJ48(
                        train
                );

        System.out.println();

        System.out.println(
                "========== J48 TEST =========="
        );

        evaluate(
                j48,
                test
        );

        // ========================================================
        // RANDOM FOREST
        // ========================================================

        RandomForest randomForest =
                trainRandomForest(
                        train
                );

        System.out.println();

        System.out.println(
                "========== RANDOM FOREST TEST =========="
        );

        evaluate(
                randomForest,
                test
        );

        // ========================================================
        // END
        // ========================================================

        System.out.println();

        System.out.println(
                "=========================================="
        );

        System.out.println(
                "Training and testing completed."
        );

        System.out.println(
                "=========================================="
        );
    }
}
