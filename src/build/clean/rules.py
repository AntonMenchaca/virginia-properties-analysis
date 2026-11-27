"""Every cleaning rule, in the order the build applies them.

Each rule names one output column. Where one function adds several columns, the first rule runs
it and the rules after it depend on that rule and do nothing themselves. Rules that need a
data-derived cutoff (D, k, the rent-break fences) derive it inside apply, so the cutoff always comes from this build's
data. The county columns and their evidence notes come from build_clean (they need the TIGER
shapes) before any rule runs.
"""

from src.build.clean import (
    area, assessment, attr_trust, composite, multi_parcel, ppsf, properties, sales_basic,
)
from src.build.clean.registry import Rule

ALL = (5, 6, 7, 8)  # exclusion flags and the composite are used by every phase


def _noop(con) -> None:
    """The column was added by the rule this one depends on."""


def _sale_scope(con) -> None:
    sales_basic.add_property_context(con)
    sales_basic.add_scope_and_price_flags(con)


def _assessment(con) -> None:
    assessment.pair_assessments(con)
    assessment.add_assessment_ratio_flag(con)


def _multi_parcel(con) -> None:
    multi_parcel.add_groups(con)
    multi_parcel.add_separate_sale_evidence(con)
    multi_parcel.add_price_to_sum_of_assessments(con)
    distance_m = multi_parcel.derive_distance_cutoff(con)
    min_size = multi_parcel.derive_size_cutoff(con)
    multi_parcel.add_multi_parcel_flag(con, distance_m, min_size)


def _attr_trust(con) -> None:
    attr_trust.add_listing_evidence(con)
    attr_trust.add_improvements_growth(con)
    attr_trust.add_attr_trust(con)


def _market_sale(con) -> None:
    composite.add_is_market_sale(con, EXCLUSION_FLAGS)


def _thin_cells(con) -> None:
    area.add_market_flags(con, area.record_thin_cell_min(con))


RULES: list[Rule] = [
    # Properties
    Rule("flag_county_mismatch", "properties", "flag",
         "RentCast's county follows the mailing city, not the location; county comes from the coordinates "
         "(TIGER boundaries) and disagreements are kept as a flag",
         "fixed: point-in-polygon against Census TIGER county boundaries", ALL,
         _noop, informational=True),  # added, with its evidence notes, by build_clean before the rules run
    Rule("flag_duplicate_record", "properties", "flag",
         "the same home under two RentCast ids that differ only in the city name; one is kept",
         "fixed: same street line, unit and zip; ranking keeps the record with sales, then assessments, then a "
         "listing, then the smallest id", ALL, properties.add_duplicate_records),
    Rule("flag_sqft_implausible", "properties", "flag", "square footage no home can have",
         f"fixed plausibility bound: under {properties.SQFT_MIN} or over {properties.SQFT_MAX:,} sqft", (5, 7, 8),
         properties.add_plausibility_flags),
    Rule("flag_bedrooms_implausible", "properties", "flag", "more bedrooms than the home's floor area can hold",
         f"fixed plausibility bound: over {properties.BEDROOMS_MAX} bedrooms and under "
         f"{properties.MIN_SQFT_PER_BEDROOM} sqft per bedroom (70 sqft is the code minimum for a room, plus "
         f"kitchen, baths and halls); 11+ bedrooms with no square footage can't be judged", (5, 7, 8), _noop,
         depends_on=("flag_sqft_implausible",)),
    Rule("flag_year_built_implausible", "properties", "flag", "build year that can't be right",
         f"fixed plausibility bound: before {properties.YEAR_BUILT_MIN} (first permanent English settlement) or "
         f"after {properties.YEAR_BUILT_MAX} (the year of the pull)", (5, 7, 8), _noop,
         depends_on=("flag_sqft_implausible",)),
    Rule("flag_zip_not_va", "properties", "flag", "zip code that isn't a Virginia ZCTA",
         "fixed: not in the Virginia ZCTA list", (5, 7, 8), _noop, depends_on=("flag_sqft_implausible",)),
    # Sales
    Rule("flag_out_of_scope_type", "sales", "flag", "not a residential home (land, commercial, apartment building, "
         "or no type)", "user decision: in scope = Single Family, Condo, Townhouse, Manufactured", ALL, _sale_scope),
    Rule("flag_missing_price", "sales", "flag", "no sale price recorded", "fixed: sale_price is NULL", ALL, _noop,
         depends_on=("flag_out_of_scope_type",)),
    Rule("flag_nominal_price", "sales", "flag", "deed transfer for nominal consideration, not a market price",
         f"fixed: sale price at most ${sales_basic.NOMINAL_PRICE_MAX}", ALL, _noop,
         depends_on=("flag_out_of_scope_type",)),
    Rule("flag_placeholder_date", "sales", "flag", "a placeholder date (1899-12-30, 1800-01-01), not a real one",
         f"fixed: before {sales_basic.PLACEHOLDER_BEFORE}", ALL, sales_basic.add_date_flags,
         depends_on=("flag_out_of_scope_type",)),
    Rule("period", "sales", "level", "study window; sales outside it stay for repeat-sales pairs",
         f"fixed: {sales_basic.WINDOW_START} to {sales_basic.WINDOW_END}", ALL, _noop,
         depends_on=("flag_placeholder_date",)),
    Rule("flag_duplicate_sale", "sales", "flag", "one sale recorded under two property ids; counting both doubles it",
         "fixed: the sale's property is a flagged duplicate record and the kept twin sold the same day", ALL,
         sales_basic.add_duplicate_sale, depends_on=("flag_duplicate_record", "flag_out_of_scope_type")),
    Rule("flag_same_day_resale", "sales", "flag", "double closing or re-recording, not a separate market sale",
         "fixed: the earlier of two sales of the same property within 1 day", ALL, sales_basic.add_resale_flags,
         depends_on=("flag_out_of_scope_type",)),
    Rule("flag_quick_resale", "sales", "flag", "resold within 2-90 days, often a flip: a real market sale, shown "
         "for analyses that want to see it", "fixed: the later sale of a resale within 2-90 days", ALL, _noop,
         depends_on=("flag_same_day_resale",), informational=True),
    Rule("flag_assessment_ratio", "sales", "flag", "price far from the home's own assessment, as in an assessor's "
         "sales-ratio study; new construction and unknown build years aren't judged",
         "data-derived: 3xIQR fences on ln(price / assessment) per county x sale year x assessment offset, "
         "fallback to statewide year x offset", ALL, _assessment,
         depends_on=("flag_duplicate_sale", "flag_nominal_price", "flag_placeholder_date")),
    Rule("flag_multi_parcel", "sales", "flag", "one deed across several parcels, each row carrying the whole price",
         "data-derived: same date + price + zip, flagged when members are within D meters of each other or the "
         "group has k+ members, unless every member shows it sold on its own (list-ratio fences or a normal "
         "assessment ratio)", ALL, _multi_parcel, depends_on=("flag_assessment_ratio",)),
    Rule("flag_ppsf_outlier", "sales", "flag", "price implausible for the home's size",
         "data-derived: 3xIQR fences on ln(price per sqft) per county x property type x sale year, fallback to "
         "statewide type x year, none below 30 sales", ALL, ppsf.add_ppsf_outlier,
         depends_on=("flag_multi_parcel", "flag_sqft_implausible")),
    Rule("attr_trust", "sales", "level", "whether today's attributes describe the home as it was when it sold",
         "data-derived growth fence: 3xIQR upper fence on ln(improvements growth) per county x assessment-year pair; "
         "fixed: built after the sale, or the sale's own listing is 2+ bedrooms off the record (1 off is set "
         "aside as a counting difference; see the listing_bedrooms_gap note)", (6, 7, 8), _attr_trust,
         depends_on=("flag_assessment_ratio", "flag_duplicate_sale")),
    # Listings
    Rule("period", "listings_sale", "level", "study window on the listing date",
         f"fixed: {sales_basic.WINDOW_START} to {sales_basic.WINDOW_END}", (5, 7, 8), area.add_listing_period),
    # Market history
    Rule("flag_thin_cell", "market_monthly", "flag", "a zip's monthly average rent backed by too few listings to "
         "be steady month to month", f"fixed convention: under {area.THIN_MIN} listings. Noise falls steadily with the "
         "listing count and never levels off, so no count can be derived (rent_noise_by_listings note)",
         (5, 6), _thin_cells),
    Rule("flag_rent_break", "market_monthly", "flag", "the month a zip's rent series jumps in level, or its listing "
         "count jumps, far more than is normal for a cell its size (RentCast source changes): growth shouldn't be "
         "measured across it",
         f"data-derived: {area.IQR_K}xIQR fences per series type (all bedrooms / bedroom split) x listing band, from "
         f"2020-2024 month-to-month log changes; rent judged where both months have {area.RENT_MIN_LISTINGS}+ "
         f"listings, listing count where both have {area.COUNT_MIN_LISTINGS}+", (5, 6), area.add_rent_breaks,
         depends_on=("flag_thin_cell",)),
    Rule("flag_sale_stats_window", "market_monthly", "flag", "sale statistics exist only from January 2024, so they "
         "can't measure 2020-2024 growth (a 2024 cross-check only)", "fixed: every sale row", (5, 6), _noop,
         depends_on=("flag_thin_cell",)),
    # ACS
    Rule("reliability", "acs", "level", "how precise an ACS estimate is",
         f"fixed (conventional ACS cutoffs): CV = (MOE / {area.Z_90}) / estimate; high under {area.CV_HIGH}, "
         f"medium to {area.CV_LOW}, low above", (7,), area.add_acs_reliability),
    Rule("flag_top_coded", "acs", "flag", "estimate at a published limit (e.g. 250,000+ or 1939-)",
         "fixed: estimate_note set, other than '-' (a missing estimate)", (7,), _noop, depends_on=("reliability",)),
]

EXCLUSION_FLAGS = [r.name for r in RULES if r.table == "sales" and r.kind == "flag" and not r.informational]

RULES.insert(
    next(i for i, r in enumerate(RULES) if r.name == "attr_trust") + 1,
    Rule("is_market_sale", "sales", "composite", "arm's-length, single-parcel residential sale: one filter for analyses",
         "composite: TRUE when every sale exclusion flag is FALSE or NULL (NULL = couldn't judge)", ALL, _market_sale,
         depends_on=tuple(EXCLUSION_FLAGS)),
)
