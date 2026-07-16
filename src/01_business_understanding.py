# ============================================================
# 01_business_understanding.py — Business Context & Problem
# ============================================================
# PURPOSE:
# Documents the real-world business problem, explains WHY
# electricity consumption prediction matters, and outlines
# the business benefits and use cases.
#
# This script serves as the "Business Understanding" phase of
# the CRISP-DM (Cross-Industry Standard Process for Data Mining)
# methodology, which is the industry-standard framework for
# data science projects.
#
# USAGE:
#   python src/01_business_understanding.py
# ============================================================

# --- Standard Library Imports ---
import os      # File path operations
import sys     # System path manipulation

# --- Add project root to Python path ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- Local Imports ---
from src.utils import print_section_header


def display_business_problem():
    """
    Explain the real-world business problem that this project addresses.
    
    Electricity consumption prediction is a core challenge in the energy
    sector, impacting utilities, industries, and consumers. This function
    provides a comprehensive business context for the project.
    """
    
    print_section_header("Business Problem Statement")
    
    print("""
    PROBLEM:
    ────────────────────────────────────────────────────────────────
    Steel manufacturing is one of the most energy-intensive industries
    in the world, consuming approximately 5-6% of global electricity.
    
    A single steel plant can consume 400-500 kWh per ton of steel 
    produced. With volatile energy prices and increasing environmental
    regulations, steel manufacturers face three critical challenges:

    1. COST MANAGEMENT:
       Electricity costs represent 20-40% of total steel production 
       costs. Without accurate consumption forecasting, plants cannot
       negotiate optimal energy contracts or schedule production during
       off-peak hours when electricity is cheaper.

    2. GRID STABILITY:
       Sudden spikes in industrial electricity demand can destabilize
       the power grid, causing brownouts or blackouts. Grid operators
       need accurate demand forecasts to maintain supply-demand balance
       and prevent infrastructure damage.

    3. SUSTAINABILITY COMPLIANCE:
       With carbon reduction targets (Paris Agreement, EU Green Deal),
       steel manufacturers must track and reduce their energy footprint.
       Predicting consumption helps identify inefficiencies, optimize
       processes, and report accurate carbon emissions data.

    OBJECTIVE:
    ────────────────────────────────────────────────────────────────
    Build a machine learning model that predicts electricity consumption
    (kWh) for a steel manufacturing facility using:
    
    - Electrical parameters (reactive power, power factor, voltage)
    - Temporal features (time of day, day of week, month, season)
    - Operational context (load type, weekday/weekend status)
    - Environmental factors (CO2 emissions as a proxy)
    
    The model will enable:
    - 15-minute ahead consumption forecasting
    - Daily and weekly demand planning
    - Anomaly detection for equipment failures
    - Carbon emission estimation and reporting
    """)


def display_importance():
    """
    Explain why electricity consumption prediction is critical
    for modern industries and energy systems.
    """
    
    print_section_header("Why Electricity Prediction Matters")
    
    print("""
    Electricity consumption prediction is important across multiple
    dimensions of modern industry and society:

    1. ECONOMIC IMPACT
    ─────────────────────────────────────────────────────────────
       - Global electricity market: $2.5+ trillion annually
       - Industrial electricity costs: $0.05-$0.15 per kWh
       - 1% improvement in forecasting accuracy can save a large 
         steel plant $500K-$2M per year through:
           * Better energy procurement contracts
           * Peak demand charge avoidance
           * Optimal production scheduling

    2. GRID OPERATIONS
    ─────────────────────────────────────────────────────────────
       - Power grids must balance supply and demand in real-time
       - Overproduction wastes resources; underproduction causes outages
       - Accurate demand forecasting enables:
           * Efficient power plant dispatch
           * Renewable energy integration planning
           * Infrastructure investment optimization

    3. ENVIRONMENTAL SUSTAINABILITY
    ─────────────────────────────────────────────────────────────
       - Electricity generation is responsible for ~25% of global 
         greenhouse gas emissions
       - Predicting consumption helps:
           * Shift loads to times when renewable energy is abundant
           * Identify and eliminate energy waste
           * Meet regulatory reporting requirements (EU ETS, EPA)
           * Calculate accurate Scope 2 carbon emissions

    4. OPERATIONAL EFFICIENCY
    ─────────────────────────────────────────────────────────────
       - Equipment running at non-optimal loads wastes energy
       - Predictive analytics identifies:
           * Inefficient machinery (low power factor)
           * Maintenance needs (unusual consumption patterns)
           * Process optimization opportunities
           * Production scheduling improvements

    5. REGULATORY COMPLIANCE
    ─────────────────────────────────────────────────────────────
       - EU Energy Efficiency Directive requires large companies 
         to conduct energy audits
       - ISO 50001 (Energy Management Systems) standard requires
         energy performance monitoring and targeting
       - Carbon border adjustment mechanisms (CBAM) require 
         accurate emission tracking for traded goods
    """)


def display_business_benefits():
    """
    List specific, quantifiable business benefits that this
    prediction system delivers to stakeholders.
    """
    
    print_section_header("Business Benefits & ROI")
    
    print("""
    STAKEHOLDER BENEFITS:
    ════════════════════════════════════════════════════════════════

    FOR PLANT MANAGERS:
    ┌──────────────────────────────────────────────────────────────┐
    │  * Reduce electricity costs by 5-15% through optimized      │
    │    production scheduling during off-peak hours              │
    │  * Predict equipment failures through anomaly detection     │
    │  * Generate automated energy efficiency reports             │
    │  * Benchmark facility performance over time                 │
    └──────────────────────────────────────────────────────────────┘

    FOR ENERGY PROCUREMENT TEAMS:
    ┌──────────────────────────────────────────────────────────────┐
    │  * Negotiate better electricity contracts using accurate     │
    │    demand forecasts                                         │
    │  * Avoid peak demand charges ($15-50/kW/month penalties)    │
    │  * Plan energy storage utilization (batteries, flywheels)   │
    │  * Optimize participation in demand response programs       │
    └──────────────────────────────────────────────────────────────┘

    FOR SUSTAINABILITY OFFICERS:
    ┌──────────────────────────────────────────────────────────────┐
    │  * Track CO2 emissions tied to electricity usage            │
    │  * Identify high-emission time periods for intervention     │
    │  * Generate ESG (Environmental, Social, Governance) reports │
    │  * Support carbon credit trading decisions                  │
    └──────────────────────────────────────────────────────────────┘

    FOR DATA SCIENCE TEAMS:
    ┌──────────────────────────────────────────────────────────────┐
    │  * Demonstrate end-to-end ML pipeline expertise             │
    │  * Showcase feature engineering on temporal data             │
    │  * Practice model comparison and hyperparameter tuning      │
    │  * Build deployment-ready applications (Streamlit)          │
    └──────────────────────────────────────────────────────────────┘
    """)


def display_use_cases():
    """
    List real-world use cases where this prediction model
    would be deployed in production environments.
    """
    
    print_section_header("Real-World Use Cases")
    
    print("""
    USE CASE 1: DEMAND RESPONSE OPTIMIZATION
    ─────────────────────────────────────────────────────────────
    Scenario: A steel plant participates in a utility's demand 
    response program, earning credits for reducing consumption 
    during grid stress events.
    
    How our model helps:
    - Predicts upcoming consumption to identify "shiftable" loads
    - Determines which 15-min intervals have flexibility
    - Calculates revenue from demand response participation
    - Recommends optimal curtailment strategy

    USE CASE 2: PREDICTIVE MAINTENANCE
    ─────────────────────────────────────────────────────────────
    Scenario: A motor's declining power factor indicates potential 
    bearing failure, which increases reactive power draw.
    
    How our model helps:
    - Detects anomalies when actual consumption deviates from 
      predicted consumption by more than a threshold
    - Flags equipment with deteriorating power factor trends
    - Triggers maintenance alerts before catastrophic failure
    - Reduces unplanned downtime by 20-30%

    USE CASE 3: PRODUCTION PLANNING
    ─────────────────────────────────────────────────────────────
    Scenario: The plant needs to schedule a batch production run 
    that requires 500 kWh over 4 hours.
    
    How our model helps:
    - Identifies the cheapest 4-hour window based on predicted 
      consumption and time-of-use electricity rates
    - Avoids peak demand charges by spreading load
    - Ensures total facility consumption stays within contract limits
    - Saves 10-20% on energy costs for flexible production runs

    USE CASE 4: CARBON REPORTING & ESG COMPLIANCE
    ─────────────────────────────────────────────────────────────
    Scenario: The company needs quarterly carbon emission reports 
    for regulatory compliance and investor disclosures.
    
    How our model helps:
    - Predicts consumption per time period
    - Maps consumption to grid emission factors (tCO2/kWh)
    - Generates granular emission reports by shift, day, month
    - Identifies opportunities to reduce emissions by shifting 
      loads to low-carbon generation periods

    USE CASE 5: ENERGY DASHBOARD & REAL-TIME MONITORING
    ─────────────────────────────────────────────────────────────
    Scenario: Management needs a live dashboard showing actual vs. 
    predicted consumption with alerts for anomalies.
    
    How our model helps:
    - Powers the Streamlit web application for real-time prediction
    - Feeds the Power BI dashboard with forecasted KPIs
    - Enables drill-down analysis by hour, day, load type
    - Provides management with actionable energy insights
    """)


def display_methodology():
    """
    Describe the CRISP-DM methodology followed in this project.
    
    CRISP-DM (Cross-Industry Standard Process for Data Mining) is
    the most widely-used methodology for data science projects in
    industry (used by 43% of organizations according to KDnuggets).
    """
    
    print_section_header("Project Methodology: CRISP-DM")
    
    print("""
    This project follows the CRISP-DM methodology, the industry 
    standard for data science projects:

    ┌─────────────────────────────────────────────────────────────┐
    │                                                             │
    │  1. BUSINESS UNDERSTANDING    <── You are here              │
    │     |                                                       │
    │  2. DATA UNDERSTANDING        (Data Loading & EDA)          │
    │     |                                                       │
    │  3. DATA PREPARATION          (Preprocessing & Feature Eng) │
    │     |                                                       │
    │  4. MODELING                  (Train 7 ML Models)           │
    │     |                                                       │
    │  5. EVALUATION                (Compare & Select Best Model) │
    │     |                                                       │
    │  6. DEPLOYMENT                (Streamlit App + Power BI)    │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘

    Key Project Metrics:
    ────────────────────
    - Primary Metric:  R-squared (R2) — variance explained
    - Error Metrics:   MAE, MSE, RMSE
    - Business Metric: Cost savings from accurate forecasting
    - Models Trained:  7 (Linear, Ridge, Lasso, Decision Tree, 
                          Random Forest, Gradient Boosting, XGBoost)
    """)


# ============================================================
# MAIN EXECUTION
# ============================================================
# When run directly, displays the complete business understanding

if __name__ == "__main__":
    
    # Display all business understanding sections in order
    display_business_problem()
    display_importance()
    display_business_benefits()
    display_use_cases()
    display_methodology()
    
    # --- Final summary ---
    print_section_header("Business Understanding Complete")
    print("  The business context has been established.")
    print("  Next Step: Load and explore the dataset (data_loader.py)")
