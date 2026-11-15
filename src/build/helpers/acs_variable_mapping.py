"""Readable names for the ACS variables pulled by src.fetch.fetch_acs.

Census column names encode table, line, and value type:

    B25070_007E   table B25070, line 007, E  = estimate
    B25070_007M                         M  = margin of error (90% confidence)
    B25070_007EA                        EA = annotation on the estimate (e.g. "250,000+")
    B25070_007MA                        MA = annotation on the margin of error

ACS_VARIABLES maps "<table>_<line>" (the `variable` column of the acs table in DuckDB)
to a short snake_case name and the official Census label. Labels come from the Census
API variable metadata for the 2024 ACS 5-year (api.census.gov/data/2024/acs/acs5/groups).

Usage:
    readable_name("B25070_007E")  ->  "rent_burden_30_to_34_9_pct"
    readable_name("B25070_007M")  ->  "rent_burden_30_to_34_9_pct_moe"
"""

import re

# table_id -> short name, Census title, and universe (who or what is counted)
ACS_TABLES: dict[str, dict[str, str]] = {
    "B01002": {"name": "median_age", "title": "Median Age by Sex", "universe": "Total population"},
    "B01003": {"name": "population", "title": "Total Population", "universe": "Total population"},
    "B08303": {
        "name": "commute_time",
        "title": "Travel Time to Work",
        "universe": "Workers 16 years and over who did not work from home",
    },
    "B15003": {
        "name": "education",
        "title": "Educational Attainment for the Population 25 Years and Over",
        "universe": "Population 25 years and over",
    },
    "B19013": {
        "name": "household_income",
        "title": "Median Household Income in the Past 12 Months (in 2024 Inflation-Adjusted Dollars)",
        "universe": "Households",
    },
    "B23025": {
        "name": "employment",
        "title": "Employment Status for the Population 16 Years and Over",
        "universe": "Population 16 years and over",
    },
    "B25001": {"name": "housing_units", "title": "Housing Units", "universe": "Housing units"},
    "B25003": {"name": "tenure", "title": "Tenure", "universe": "Occupied housing units"},
    "B25024": {"name": "units_in_structure", "title": "Units in Structure", "universe": "Housing units"},
    "B25035": {"name": "year_built", "title": "Median Year Structure Built", "universe": "Housing units"},
    "B25064": {
        "name": "gross_rent",
        "title": "Median Gross Rent (Dollars)",
        "universe": "Renter-occupied housing units paying cash rent",
    },
    "B25070": {
        "name": "rent_burden",
        "title": "Gross Rent as a Percentage of Household Income in the Past 12 Months",
        "universe": "Renter-occupied housing units",
    },
    "B25071": {
        "name": "rent_pct_income",
        "title": "Median Gross Rent as a Percentage of Household Income in the Past 12 Months",
        "universe": "Renter-occupied housing units paying cash rent",
    },
    "B25077": {"name": "home_value", "title": "Median Value (Dollars)", "universe": "Owner-occupied housing units"},
}

# "<table>_<line>" -> (snake_case name, official Census label)
ACS_VARIABLES: dict[str, tuple[str, str]] = {
    # B01002 Median age by sex
    "B01002_001": ("median_age", "Median age -- Total"),
    "B01002_002": ("median_age_male", "Median age -- Male"),
    "B01002_003": ("median_age_female", "Median age -- Female"),
    # B01003 Total population
    "B01003_001": ("total_population", "Total"),
    # B08303 Travel time to work
    "B08303_001": ("commuters_total", "Total"),
    "B08303_002": ("commute_under_5_min", "Less than 5 minutes"),
    "B08303_003": ("commute_5_to_9_min", "5 to 9 minutes"),
    "B08303_004": ("commute_10_to_14_min", "10 to 14 minutes"),
    "B08303_005": ("commute_15_to_19_min", "15 to 19 minutes"),
    "B08303_006": ("commute_20_to_24_min", "20 to 24 minutes"),
    "B08303_007": ("commute_25_to_29_min", "25 to 29 minutes"),
    "B08303_008": ("commute_30_to_34_min", "30 to 34 minutes"),
    "B08303_009": ("commute_35_to_39_min", "35 to 39 minutes"),
    "B08303_010": ("commute_40_to_44_min", "40 to 44 minutes"),
    "B08303_011": ("commute_45_to_59_min", "45 to 59 minutes"),
    "B08303_012": ("commute_60_to_89_min", "60 to 89 minutes"),
    "B08303_013": ("commute_90_plus_min", "90 or more minutes"),
    # B15003 Educational attainment, population 25+
    "B15003_001": ("pop_25_plus", "Total"),
    "B15003_002": ("edu_no_schooling", "No schooling completed"),
    "B15003_003": ("edu_nursery", "Nursery school"),
    "B15003_004": ("edu_kindergarten", "Kindergarten"),
    "B15003_005": ("edu_grade_1", "1st grade"),
    "B15003_006": ("edu_grade_2", "2nd grade"),
    "B15003_007": ("edu_grade_3", "3rd grade"),
    "B15003_008": ("edu_grade_4", "4th grade"),
    "B15003_009": ("edu_grade_5", "5th grade"),
    "B15003_010": ("edu_grade_6", "6th grade"),
    "B15003_011": ("edu_grade_7", "7th grade"),
    "B15003_012": ("edu_grade_8", "8th grade"),
    "B15003_013": ("edu_grade_9", "9th grade"),
    "B15003_014": ("edu_grade_10", "10th grade"),
    "B15003_015": ("edu_grade_11", "11th grade"),
    "B15003_016": ("edu_grade_12_no_diploma", "12th grade, no diploma"),
    "B15003_017": ("edu_high_school_diploma", "Regular high school diploma"),
    "B15003_018": ("edu_ged", "GED or alternative credential"),
    "B15003_019": ("edu_some_college_under_1_yr", "Some college, less than 1 year"),
    "B15003_020": ("edu_some_college_no_degree", "Some college, 1 or more years, no degree"),
    "B15003_021": ("edu_associates", "Associate's degree"),
    "B15003_022": ("edu_bachelors", "Bachelor's degree"),
    "B15003_023": ("edu_masters", "Master's degree"),
    "B15003_024": ("edu_professional", "Professional school degree"),
    "B15003_025": ("edu_doctorate", "Doctorate degree"),
    # B19013 Median household income (2024 dollars)
    "B19013_001": ("median_household_income", "Median household income in the past 12 months (in 2024 inflation-adjusted dollars)"),
    # B23025 Employment status, population 16+
    "B23025_001": ("pop_16_plus", "Total"),
    "B23025_002": ("in_labor_force", "In labor force"),
    "B23025_003": ("civilian_labor_force", "In labor force: Civilian labor force"),
    "B23025_004": ("employed", "In labor force: Civilian labor force: Employed"),
    "B23025_005": ("unemployed", "In labor force: Civilian labor force: Unemployed"),
    "B23025_006": ("armed_forces", "In labor force: Armed Forces"),
    "B23025_007": ("not_in_labor_force", "Not in labor force"),
    # B25001 Housing units
    "B25001_001": ("housing_units", "Total"),
    # B25003 Tenure
    "B25003_001": ("occupied_units", "Total"),
    "B25003_002": ("owner_occupied", "Owner occupied"),
    "B25003_003": ("renter_occupied", "Renter occupied"),
    # B25024 Units in structure
    "B25024_001": ("bldg_total", "Total"),
    "B25024_002": ("bldg_1_unit_detached", "1, detached"),
    "B25024_003": ("bldg_1_unit_attached", "1, attached"),
    "B25024_004": ("bldg_2_units", "2"),
    "B25024_005": ("bldg_3_4_units", "3 or 4"),
    "B25024_006": ("bldg_5_9_units", "5 to 9"),
    "B25024_007": ("bldg_10_19_units", "10 to 19"),
    "B25024_008": ("bldg_20_49_units", "20 to 49"),
    "B25024_009": ("bldg_50_plus_units", "50 or more"),
    "B25024_010": ("bldg_mobile_home", "Mobile home"),
    "B25024_011": ("bldg_boat_rv_van", "Boat, RV, van, etc."),
    # B25035 Median year structure built
    "B25035_001": ("median_year_built", "Median year structure built"),
    # B25064 Median gross rent
    "B25064_001": ("median_gross_rent", "Median gross rent"),
    # B25070 Gross rent as a percentage of household income
    "B25070_001": ("renter_households", "Total"),
    "B25070_002": ("rent_burden_under_10_pct", "Less than 10.0 percent"),
    "B25070_003": ("rent_burden_10_to_14_9_pct", "10.0 to 14.9 percent"),
    "B25070_004": ("rent_burden_15_to_19_9_pct", "15.0 to 19.9 percent"),
    "B25070_005": ("rent_burden_20_to_24_9_pct", "20.0 to 24.9 percent"),
    "B25070_006": ("rent_burden_25_to_29_9_pct", "25.0 to 29.9 percent"),
    "B25070_007": ("rent_burden_30_to_34_9_pct", "30.0 to 34.9 percent"),
    "B25070_008": ("rent_burden_35_to_39_9_pct", "35.0 to 39.9 percent"),
    "B25070_009": ("rent_burden_40_to_49_9_pct", "40.0 to 49.9 percent"),
    "B25070_010": ("rent_burden_50_plus_pct", "50.0 percent or more"),
    "B25070_011": ("rent_burden_not_computed", "Not computed"),
    # B25071 Median gross rent as a percentage of household income
    "B25071_001": ("median_rent_pct_income", "Median gross rent as a percentage of household income"),
    # B25077 Median home value
    "B25077_001": ("median_home_value", "Median value (dollars)"),
}

SUFFIXES = {"E": "", "M": "_moe", "EA": "_note", "MA": "_moe_note"}
_COLUMN = re.compile(r"([A-Z]\d{5}_\d{3})(EA|MA|E|M)")


def readable_name(column: str) -> str:
    """Translate a raw Census column name; columns like GEO_ID or NAME come back unchanged."""
    match = _COLUMN.fullmatch(column)
    if not match or match.group(1) not in ACS_VARIABLES:
        return column
    variable, suffix = match.groups()
    return ACS_VARIABLES[variable][0] + SUFFIXES[suffix]
