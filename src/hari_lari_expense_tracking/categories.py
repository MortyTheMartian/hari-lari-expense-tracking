"""The controlled expense vocabulary.

Consolidated from the 41 free-text values in the first 437 rows of the original
spreadsheet. `LEGACY_CATEGORY_2` maps every old value onto a current one so the
existing history can be migrated and so the classifier can be scored against it.
"""

from enum import StrEnum


class Category1(StrEnum):
    CONSTRUCTION = "Construction"
    OPERATIONS = "Operations"
    MARKETING = "Marketing"
    RENT = "Rent"
    OTHER = "Other"


class Category2(StrEnum):
    # Construction
    CONSTRUCTION_MATERIALS = "Construction Materials"
    CONSTRUCTION_LABOUR = "Construction Labour"
    FURNITURE = "Furniture"
    BAR_KITCHEN_FIT_OUT = "Bar/Kitchen Fit Out"
    SPACE_FIT_OUT = "Space Fit Out"
    INSTALLATION = "Installation"
    WASTE_DISPOSAL = "Waste Disposal"
    DESIGN = "Design"

    # Operations
    SUPPLIES = "Supplies"
    STAFF_SALARY = "Staff Salary"
    STAFF_EXPENSES = "Staff Expenses"
    HINDU_OFFERINGS = "Hindu Offerings"
    SECURITY = "Security"
    PROPERTY_MANAGEMENT = "Property Management"
    CASH_MANAGEMENT = "Cash Management"
    OFFICE_ADMIN = "Office & Admin"
    IT_SERVICES = "IT Tools & Services"

    # Marketing
    MARKETING_MATERIALS = "Marketing Materials"
    BRANDING = "Branding"
    SOCIAL_MEDIA = "Social Media"
    EVENTS = "Events"

    # Rent
    LEASE = "Lease"

    # Shared across several top-level categories
    TOOLS_EQUIPMENT = "Tools & Equipment"
    TRANSPORT = "Transport"
    UTILITIES_SERVICES = "Utilities & Services"
    UNCATEGORISED = "Uncategorised"


_SHARED = frozenset(
    {
        Category2.TOOLS_EQUIPMENT,
        Category2.TRANSPORT,
        Category2.UTILITIES_SERVICES,
        Category2.UNCATEGORISED,
    }
)

ALLOWED_PAIRS: dict[Category1, frozenset[Category2]] = {
    Category1.CONSTRUCTION: _SHARED
    | {
        Category2.CONSTRUCTION_MATERIALS,
        Category2.CONSTRUCTION_LABOUR,
        Category2.FURNITURE,
        Category2.BAR_KITCHEN_FIT_OUT,
        Category2.SPACE_FIT_OUT,
        Category2.INSTALLATION,
        Category2.WASTE_DISPOSAL,
        Category2.DESIGN,
    },
    Category1.OPERATIONS: _SHARED
    | {
        Category2.SUPPLIES,
        Category2.STAFF_SALARY,
        Category2.STAFF_EXPENSES,
        Category2.HINDU_OFFERINGS,
        Category2.SECURITY,
        Category2.PROPERTY_MANAGEMENT,
        Category2.CASH_MANAGEMENT,
        Category2.OFFICE_ADMIN,
        Category2.IT_SERVICES,
        Category2.EVENTS,
    },
    Category1.MARKETING: _SHARED
    | {
        Category2.MARKETING_MATERIALS,
        Category2.BRANDING,
        Category2.SOCIAL_MEDIA,
        Category2.EVENTS,
        Category2.IT_SERVICES,
    },
    Category1.RENT: _SHARED | {Category2.LEASE},
    Category1.OTHER: _SHARED,
}

# Some old values mean different things depending on their top-level category:
# under Construction, "Salary" is the build crew and their kasbon advances, while
# under Operations it is the cafe staff. These are checked first.
LEGACY_BY_CATEGORY: dict[tuple[Category1, str], Category2] = {
    (Category1.CONSTRUCTION, "salary"): Category2.CONSTRUCTION_LABOUR,
    (Category1.CONSTRUCTION, "staff salary"): Category2.CONSTRUCTION_LABOUR,
    (Category1.CONSTRUCTION, "payroll / salary"): Category2.CONSTRUCTION_LABOUR,
}

# Old spreadsheet value -> current value, regardless of top-level category. Keys
# are matched case-insensitively after collapsing whitespace.
LEGACY_CATEGORY_2: dict[str, Category2] = {
    "construction materials and tools": Category2.CONSTRUCTION_MATERIALS,
    "roof material": Category2.CONSTRUCTION_MATERIALS,
    "salary": Category2.STAFF_SALARY,
    "payroll / salary": Category2.STAFF_SALARY,
    "construction works 1st week": Category2.CONSTRUCTION_LABOUR,
    "kitchen fit out": Category2.BAR_KITCHEN_FIT_OUT,
    "space fit out": Category2.SPACE_FIT_OUT,
    "construction tools": Category2.TOOLS_EQUIPMENT,
    "equipment": Category2.TOOLS_EQUIPMENT,
    "tools": Category2.TOOLS_EQUIPMENT,
    "electricity": Category2.UTILITIES_SERVICES,
    "utilities & services": Category2.UTILITIES_SERVICES,
    "construction waste": Category2.WASTE_DISPOSAL,
    "construction": Category2.UNCATEGORISED,
    "??": Category2.UNCATEGORISED,
    "food": Category2.STAFF_EXPENSES,
    "admin/office supplies": Category2.OFFICE_ADMIN,
    "it tools/services": Category2.IT_SERVICES,
    "direct event costs": Category2.EVENTS,
    "content creation": Category2.SOCIAL_MEDIA,
}


def is_allowed_pair(category_1: Category1, category_2: Category2) -> bool:
    return category_2 in ALLOWED_PAIRS[category_1]


def normalise_legacy_category_2(value: str, category_1: Category1) -> Category2 | None:
    """Map a value from the original spreadsheet onto the current vocabulary.

    Returns None when the value has no counterpart, which is the case for the
    descriptions that leaked into the category column. The result is always a
    legal pair with `category_1`, so a mapping that would place a sub-category
    under the wrong top-level category yields None rather than a bad row.
    """
    key = " ".join(value.split()).casefold()
    candidate = LEGACY_BY_CATEGORY.get((category_1, key)) or LEGACY_CATEGORY_2.get(key)
    if candidate is None:
        for current in Category2:
            if current.value.casefold() == key:
                candidate = current
                break
    if candidate is None or not is_allowed_pair(category_1, candidate):
        return None
    return candidate
