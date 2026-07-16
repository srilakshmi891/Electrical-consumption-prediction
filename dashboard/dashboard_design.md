# Power BI Dashboard Specification — Energy Analytics Portal

This document defines the layout, measurements, and design guidelines for building the **Steel Industry Energy Analytics Dashboard** in Power BI Desktop. The dashboard is powered by the cleaned and compiled [dashboard_data.csv](file:///c:/Users/gadde/OneDrive/Desktop/Electricity%20Consumption%20Prediction/dashboard/dashboard_data.csv).

---

## 🎨 Theme & Design System

To ensure a premium and high-end design, apply the following visual parameters:

*   **Background Style:** Dark Theme
    *   *Canvas Background:* `#0f172a` (Slate 900) | Transparency: 0%
    *   *Card Background (Visuals):* `#1e293b` (Slate 800) | Transparency: 20%
    *   *Visual Borders:* 1px solid `#334155` (Slate 700) with **8px rounded corners**
*   **Color Palette:**
    *   *Primary Accent (Actuals):* `#3b82f6` (Vibrant Blue)
    *   *Secondary Accent (Predictions):* `#f59e0b` (Warm Amber)
    *   *Good/High Efficiency:* `#10b981` (Emerald Green)
    *   *Bad/Low Efficiency:* `#ef4444` (Vibrant Red)
    *   *General Text:* `#f8fafc` (Slate 50)
    *   *Sub-Labels:* `#94a3b8` (Slate 400)
*   **Typography:**
    *   *Headers:* `Segoe UI Semibold` or `Outfit`
    *   *Body/Values:* `Segoe UI` or `Inter`

---

## 📐 Page Layout Schema

The dashboard is structured on a single 16:9 responsive page:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  TITLE: Steel Industry Energy Analytics Portal                       SLICERS (TOP BAR) │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐   │
│ │ Avg kWh Card │ │ Pred kWh Card│ │ Total CO2    │ │ Avg Lag PF   │ │ Estimated    │   │
│ │ {Avg kWh}    │ │ {Avg Pred}   │ │ {Total CO2}  │ │ {Avg PF}     │ │ Savings      │   │
│ └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ ┌─────────────────────────────────────────────────┐ ┌────────────────────────────────┐ │
│ │ 1. Actual vs Predicted Usage Trends             │ │ 2. Consumption by Load Type    │ │
│ │ (Time-Series Area/Line Chart)                  │ │ (Donut Chart)                  │ │
│ └─────────────────────────────────────────────────┘ └────────────────────────────────┘ │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ ┌──────────────────────┐ ┌────────────────────────┐ ┌────────────────────────────────┐ │
│ │ 3. Hourly Profile    │ │ 4. Daily Patterns      │ │ 5. Efficiency Diagnostic       │ │
│ │ (Line Chart)         │ │ (Bar Chart)            │ │ (Scatter: PF vs Consumption)   │ │
│ └──────────────────────┘ └────────────────────────┘ └────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧮 Custom DAX Measures

Create a dedicated table named `_Measures` and implement the following DAX calculations:

### 1. Average Actual Consumption (kWh)
```dax
Avg Actual kWh = AVERAGE(dashboard_data[Usage_kWh])
```
*Format: Decimal Number (1 decimal place)*

### 2. Average Predicted Consumption (kWh)
```dax
Avg Predicted kWh = AVERAGE(dashboard_data[Predicted_Usage_kWh])
```
*Format: Decimal Number (1 decimal place)*

### 3. Total CO2 Emissions (tCO2)
```dax
Total CO2 Emissions = SUM(dashboard_data[CO2(tCO2)])
```
*Format: Decimal Number (2 decimal places)*

### 4. Mean Absolute Error (MAE)
```dax
MAE = AVERAGE(dashboard_data[Absolute_Error])
```
*Format: Decimal Number (3 decimal places)*

### 5. Prediction R² Score (Verification Measure)
```dax
R2 Score = 
VAR MeanActual = CALCULATE(AVERAGE(dashboard_data[Usage_kWh]), ALL(dashboard_data))
VAR SSRes = SUMX(dashboard_data, POWER(dashboard_data[Usage_kWh] - dashboard_data[Predicted_Usage_kWh], 2))
VAR SSTot = SUMX(dashboard_data, POWER(dashboard_data[Usage_kWh] - MeanActual, 2))
RETURN 1 - DIVIDE(SSRes, SSTot)
```
*Format: Percentage (2 decimal places)*

### 6. Estimated Financial Savings (USD)
Calculates potential savings by shifting 15% of high-power operations (`Maximum_Load` during peak hours 9 AM–5 PM) to off-peak periods (average cost reduction of $0.04/kWh).
```dax
Potential Savings = 
SUMX(
    FILTER(
        dashboard_data, 
        dashboard_data[Load_Type] = "Maximum_Load" && 
        dashboard_data[Hour] >= 9 && 
        dashboard_data[Hour] <= 17
    ),
    dashboard_data[Usage_kWh] * 0.15 * 0.04
)
```
*Format: Currency ($ USD, 0 decimal places)*

---

## 🖼️ Visual Configurations

### 1. KPI Cards (Top Banner)
*   **Card 1 (Actual Usage):** Field: `[Avg Actual kWh]` | Label: "Avg Active Load" | Callout Value Size: 24pt
*   **Card 2 (Predicted Usage):** Field: `[Avg Predicted kWh]` | Label: "Avg Predicted Load" | Callout Value Color: `#f59e0b`
*   **Card 3 (Carbon Footprint):** Field: `[Total CO2 Emissions]` | Label: "Total Carbon Footprint"
*   **Card 4 (Efficiency Ratio):** Field: `Average of Lagging_Current_Power_Factor` | Label: "Avg Lagging PF" | Conditional Formatting: Red if < 85%, Green if >= 85%
*   **Card 5 (Economic Opportunity):** Field: `[Potential Savings]` | Label: "Load-Shifting Opportunity" | Callout Value Color: `#10b981`

### 2. Actual vs. Predicted Trends (Line & Clustered Column Chart)
*   **X-Axis:** `date` (Drill down: Month -> Day -> Time)
*   **Y-Axis (Columns):** `[Avg Actual kWh]` (Color: `#3b82f6`)
*   **Y-Axis (Line):** `[Avg Predicted kWh]` (Color: `#f59e0b`, Line width: 3px)
*   **Title:** "Active Load: Actual vs. Model Prediction"

### 3. Consumption by Operational Load (Donut Chart)
*   **Legend:** `Load_Type`
*   **Values:** `[Avg Actual kWh]`
*   **Color Mapping:** Maximum Load = `#ef4444`, Medium Load = `#f59e0b`, Light Load = `#3b82f6`
*   **Title:** "Load Intensity Distribution"

### 4. Hourly Peak Load Profile (Area Chart)
*   **X-Axis:** `Hour` (Continuous, 0 to 23)
*   **Y-Axis:** `[Avg Actual kWh]`
*   **Legend:** `WeekStatus` (Weekday vs. Weekend)
*   **Title:** "Hourly Shift Patterns: Weekday vs Weekend"

### 5. Day-of-Week Load Profile (Clustered Column Chart)
*   **X-Axis:** `Day_of_week` (Sorted by `DayOfWeek` index column, Monday -> Sunday)
*   **Y-Axis:** `[Avg Actual kWh]`
*   **Title:** "Average Active Load by Production Day"

### 6. Power Factor vs. Consumption (Scatter Plot)
*   **X-Axis:** `Lagging_Current_Power_Factor`
*   **Y-Axis:** `Usage_kWh`
*   **Legend:** `Load_Type`
*   **Title:** "Efficiency Diagnostics: Power Factor vs Active Load"
*   *Adding a Reference Line:* Constant line on X-axis at 85% (Utility penalty threshold).

---

## 🎛️ Interactive Filters (Top Bar Slicers)

1.  **Date Slicer:** Relative Date Range slider.
2.  **Load Type Slicer:** Horizontal tile selection button block (`Light_Load` / `Medium_Load` / `Maximum_Load`).
3.  **Week Status Slicer:** Dropdown selection (`Weekday` / `Weekend`).
4.  **Day of Week Slicer:** Multi-select dropdown list.
