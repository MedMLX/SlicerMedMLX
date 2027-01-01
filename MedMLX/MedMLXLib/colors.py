"""Anatomical display colors and SNOMED CT terminology for Slicer segments."""

from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TerminologyInfo:
    category_code: str
    category_meaning: str
    type_code: str
    type_meaning: str
    laterality_code: str | None = None
    laterality_meaning: str | None = None
    scheme: str = "SCT"


# Keep the ordered palette in sync with medmlx.org/docs/hero/anatomy.py.
BONE, MUSCLE, ARTERY, VEIN, LUNG = (
    (232, 218, 186),
    (198, 130, 118),
    (224, 48, 52),
    (48, 102, 224),
    (150, 196, 236),
)
_PALETTE: list[tuple[tuple[str, ...], tuple[int, int, int]]] = [
    (("tumor", "tumour", "lesion", "cyst"), (64, 224, 96)),
    (("hepatic vessel", "portal", "splenic vein"), (56, 196, 232)),
    (("pulmonary_vein",), (232, 104, 150)),
    (("liver",), (146, 62, 46)),
    (("spleen",), (128, 88, 206)),
    (("adrenal",), (184, 228, 60)),
    (("kidney",), (242, 150, 36)),
    (("gallbladder",), (28, 164, 138)),
    (("pancrea",), (250, 210, 60)),
    (("esophag",), (240, 150, 200)),
    (("stomach",), (214, 86, 160)),
    (("duodenum",), (246, 164, 200)),
    (("small_bowel",), (150, 186, 120)),
    (("colon", "rectum"), (204, 184, 72)),
    (("bladder",), (244, 226, 118)),
    (("prostate",), (150, 120, 224)),
    (("thyroid",), (222, 92, 150)),
    (("trachea",), (170, 216, 238)),
    (("heart", "cardiac", "atrial", "myocard"), (164, 36, 62)),
    (("ventricle", "inf_lat_vent", "csf"), (120, 190, 230)),
    (("aorta", "artery", "trunk", "carotid", "subclavian"), ARTERY),
    (("vena", "vein"), VEIN),
    (("spinal", "cord"), (255, 214, 48)),
    (("brain", "hippocamp"), (240, 200, 196)),
    (("lung",), LUNG),
    (("gluteus", "autochthon", "iliopsoas", "muscle"), MUSCLE),
    (("costal", "cartilage"), (220, 214, 198)),
    (
        (
            "vertebra",
            "rib",
            "sacrum",
            "_hip_",  # whole token, unlike the other stem matches
            "femur",
            "humerus",
            "scapula",
            "clavic",
            "sternum",
            "skull",
            "spine",
            "coccyx",
        ),
        BONE,
    ),
]


def fallback_color(value: int) -> tuple[float, float, float]:
    """Deterministic, well-separated RGB color for a label value."""
    hue = (value * 0.6180339887498949) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75 if value % 2 else 0.9, 0.95 if value % 3 else 0.8)
    return (round(r, 4), round(g, 4), round(b, 4))


def anatomical_color(name: str, value: int) -> tuple[float, float, float]:
    key = "_" + re.sub(r"[^a-z0-9]+", "_", name.casefold()) + "_"
    for keywords, (red, green, blue) in _PALETTE:
        if any(word.replace(" ", "_") in key for word in keywords):
            return round(red / 255, 4), round(green / 255, 4), round(blue / 255, 4)
    return fallback_color(value)


# Mirror medmlx.dicom_seg without importing the external DICOM runtime.
# Verified SNOMED CT (SCT) category, property type, and laterality codes.
_CAT_STRUCTURE = ("91723000", "Anatomical Structure")
_CAT_ORGAN = ("91772007", "Organ")
_CAT_TISSUE = ("85756007", "Tissue")
_CAT_ABNORMAL = ("49755003", "Morphologically Abnormal Structure")

_LAT_LEFT = ("7771000", "Left")
_LAT_RIGHT = ("24028007", "Right")
_LAT_BILATERAL = ("51440002", "Bilateral")

_VERTEBRA_RE = re.compile(r"(?:c[1-7]|t(?:[1-9]|1[0-2])|l[1-5]|s1)")

_CodePair = tuple[str, str]


# The first matching group wins. Findings take precedence over anatomy.
_PATHOLOGY: tuple[tuple[set[str], _CodePair], ...] = (
    (
        {
            "hemorrhage",
            "haemorrhage",
            "hematoma",
            "haematoma",
            "bleed",
            "bleeding",
            "ich",
            "ivh",
            "sdh",
            "edh",
            "sah",
        },
        ("50960005", "Hemorrhage"),
    ),
    ({"edema", "oedema"}, ("79654002", "Edema")),
    ({"cyst", "cysts"}, ("367643001", "Cyst")),
    ({"nodule", "nodules"}, ("27925004", "Nodule")),
    (
        {
            "tumor",
            "tumour",
            "tumors",
            "tumours",
            "cancer",
            "carcinoma",
            "adenocarcinoma",
            "adenocarcinomas",
            "hcc",
            "pdac",
            "gbm",
            "glioma",
            "metastasis",
            "metastases",
            "sarcoma",
            "melanoma",
            "lymphoma",
        },
        ("108369006", "Tumor"),
    ),
    ({"neoplasm", "neoplasms"}, ("108369006", "Neoplasm")),
    ({"mass", "masses"}, ("4147007", "Mass")),
    ({"lesion", "lesions"}, ("52988006", "Lesion")),
    (
        {
            "abnormality",
            "abnormalities",
            "infiltrate",
            "infiltrates",
            "fracture",
            "fractures",
            "consolidation",
            "consolidations",
        },
        _CAT_ABNORMAL,
    ),
)

# Aliases, category, property type and whether to retain the laterality modifier.
_ANATOMY: tuple[tuple[set[str], _CodePair, _CodePair, bool], ...] = (
    ({"vein", "veins", "azygos", "vena"}, _CAT_STRUCTURE, ("29092000", "Vein"), True),
    (
        {"artery", "arteries", "carotid", "coronary", "celiac", "subclavian", "brachiocephalic"},
        _CAT_STRUCTURE,
        ("51114001", "Artery"),
        True,
    ),
    ({"vessel", "vessels", "vascular"}, _CAT_STRUCTURE, ("59820001", "Blood Vessel"), True),
    ({"liver", "hepatic", "couinaud"}, _CAT_ORGAN, ("10200004", "Liver"), True),
    ({"spleen", "splenic"}, _CAT_ORGAN, ("78961009", "Spleen"), False),
    ({"kidney", "kidneys", "renal"}, _CAT_ORGAN, ("64033007", "Kidney"), True),
    ({"prostate", "prostatic", "pz", "tz"}, _CAT_ORGAN, ("41216001", "Prostate"), False),
    ({"pancreas", "pancreatic"}, _CAT_ORGAN, ("15776009", "Pancreas"), False),
    ({"stomach", "gastric"}, _CAT_ORGAN, ("69695003", "Stomach"), False),
    ({"gallbladder"}, _CAT_ORGAN, ("28231008", "Gallbladder"), False),
    ({"adrenal"}, _CAT_ORGAN, ("23451007", "Adrenal gland"), True),
    ({"bladder"}, _CAT_ORGAN, ("89837001", "Bladder"), False),
    ({"cartilage", "cartilages"}, _CAT_TISSUE, ("309312004", "Cartilage"), True),
    ({"thyroid"}, _CAT_ORGAN, ("69748006", "Thyroid"), True),
    ({"lung", "lungs", "pulmonary"}, _CAT_ORGAN, ("39607008", "Lung"), True),
    ({"heart", "cardiac"}, _CAT_ORGAN, ("80891009", "Heart"), False),
    ({"esophagus", "oesophagus"}, _CAT_ORGAN, ("32849002", "Esophagus"), False),
    ({"trachea"}, _CAT_STRUCTURE, ("44567001", "Trachea"), False),
    ({"rectum"}, _CAT_ORGAN, ("34402009", "Rectum"), False),
    ({"colon"}, _CAT_ORGAN, ("71854001", "Colon"), False),
    ({"largebowel"}, _CAT_ORGAN, ("14742008", "Large intestine"), False),
    ({"duodenum"}, _CAT_ORGAN, ("38848004", "Duodenum"), False),
    ({"smallbowel"}, _CAT_ORGAN, ("30315005", "Small intestine"), False),
    ({"breast"}, _CAT_ORGAN, ("76752008", "Breast"), True),
    ({"spinalcord"}, _CAT_STRUCTURE, ("2748008", "Spinal cord"), False),
    (
        {
            "brain",
            "cerebrum",
            "cerebellum",
            "hippocampus",
            "cortex",
            "amygdala",
            "thalamus",
            "caudate",
            "putamen",
            "pallidum",
            "brainstem",
        },
        _CAT_ORGAN,
        ("12738006", "Brain"),
        True,
    ),
    ({"skull", "cranium"}, _CAT_STRUCTURE, ("89546000", "Skull"), False),
    ({"sacrum"}, _CAT_STRUCTURE, ("54735007", "Sacrum"), False),
    ({"spine"}, _CAT_STRUCTURE, ("421060004", "Spine"), False),
    ({"vertebra", "vertebrae"}, _CAT_STRUCTURE, ("51282000", "Vertebra"), False),
    ({"rib", "ribs"}, _CAT_STRUCTURE, ("113197003", "Rib"), True),
    ({"sternum"}, _CAT_STRUCTURE, ("56873002", "Sternum"), False),
    ({"femur"}, _CAT_STRUCTURE, ("71341001", "Femur"), True),
    ({"pelvis"}, _CAT_STRUCTURE, ("816092008", "Pelvis"), True),
    ({"hip", "iliac"}, _CAT_STRUCTURE, ("29836001", "Hip"), True),
    ({"humerus"}, _CAT_STRUCTURE, ("85050009", "Humerus"), True),
    ({"scapula"}, _CAT_STRUCTURE, ("79601000", "Scapula"), True),
    ({"clavicle"}, _CAT_STRUCTURE, ("51299004", "Clavicle"), True),
    (
        {"muscle", "muscles", "gluteus", "iliopsoas", "autochthon", "psoas", "pectoralis"},
        _CAT_TISSUE,
        ("71616004", "Muscle"),
        True,
    ),
    ({"fat", "adipose", "sat", "vat"}, _CAT_TISSUE, ("55603005", "Fat"), True),
    ({"bone", "bones", "skeleton", "costal"}, _CAT_TISSUE, ("272673000", "Bone"), True),
)


def _classify_label(name: str) -> tuple[_CodePair, _CodePair, _CodePair | None]:
    """Map a segmentation label name to conservative SNOMED CT category, type, and laterality."""
    if not name:
        return (_CAT_STRUCTURE, _CAT_STRUCTURE, None)
    tokens = re.findall(r"[a-z0-9]+", name.casefold())
    if not tokens:
        return (_CAT_STRUCTURE, _CAT_STRUCTURE, None)
    words = set(tokens)

    laterality: _CodePair | None = None
    if "bilateral" in words:
        laterality = _LAT_BILATERAL
    elif "left" in words and "right" not in words:
        laterality = _LAT_LEFT
    elif "right" in words and "left" not in words:
        laterality = _LAT_RIGHT

    # Pathology is checked first so findings such as liver_tumor or kidney_cyst_left
    # receive abnormal-structure codes rather than normal organ codes.
    if "pericardial" in words and "effusion" in words:
        return (_CAT_ABNORMAL, ("373945007", "Pericardial effusion"), None)
    if "pleural" in words and "effusion" in words:
        return (_CAT_ABNORMAL, ("60046008", "Pleural effusion"), laterality)
    for aliases, code in _PATHOLOGY:
        if not words.isdisjoint(aliases):
            return _CAT_ABNORMAL, code, laterality

    if "implant" in words or {"prostate", "uterus"} <= words:
        return _CAT_STRUCTURE, _CAT_STRUCTURE, laterality

    # Compound labels joined with "and" (e.g. portal_vein_and_splenic_vein) fall back
    # to a broader valid parent concept rather than dropping one of the combined structures.
    if "and" in words:
        if words & {"vein", "veins", "venous"} and not words & {"artery", "arteries"}:
            return (_CAT_STRUCTURE, ("29092000", "Vein"), laterality)
        if words & {"artery", "arteries"} and not words & {"vein", "veins", "venous"}:
            return (_CAT_STRUCTURE, ("51114001", "Artery"), laterality)
        if words & {"vessel", "vessels", "vascular", "vein", "veins", "artery", "arteries"}:
            return (_CAT_STRUCTURE, ("59820001", "Blood Vessel"), laterality)
        return (_CAT_STRUCTURE, _CAT_STRUCTURE, laterality)

    # Cerebral ventricles must precede cardiac ventricles so brain/ventricle labels stay cerebral.
    if words & {"ventricle", "ventricles"} and not (words & {"heart", "cardiac", "myocardium"}):
        if words & {"third", "3rd"}:
            return (_CAT_STRUCTURE, ("49841001", "Third ventricle"), None)
        if words & {"fourth", "4th"}:
            return (_CAT_STRUCTURE, ("35918002", "Fourth Ventricle"), None)
        if words & {
            "lateral",
            "horn",
            "horns",
            "trigone",
            "frontal",
            "occipital",
            "temporal",
            "body",
        }:
            return (_CAT_STRUCTURE, ("66720007", "Lateral Ventricle"), laterality)
        if words & {"cerebral", "brain"}:
            return (_CAT_STRUCTURE, ("35764002", "Brain ventricle"), laterality)

    # Cardiac chambers and myocardium encode sidedness in their anatomy rather than as
    # paired-organ laterality modifiers.
    if words & {"myocardium", "myo"} or ("cardiac" in words and "muscle" in words):
        return (_CAT_TISSUE, ("122448007", "Cardiac muscle"), None)
    if "lv" in words or ("left" in words and words & {"ventricle", "ventricular"}):
        return (_CAT_STRUCTURE, ("87878005", "Left ventricle"), None)
    if "rv" in words or ("right" in words and words & {"ventricle", "ventricular"}):
        return (_CAT_STRUCTURE, ("53085002", "Right ventricle"), None)
    if "la" in words or ("left" in words and words & {"atrium", "atrial"}):
        return (_CAT_STRUCTURE, ("82471001", "Left atrium"), None)
    if "ra" in words or ("right" in words and words & {"atrium", "atrial"}):
        return (_CAT_STRUCTURE, ("73829009", "Right atrium"), None)
    if "ventricle" in words:
        return (_CAT_STRUCTURE, ("21814001", "Ventricle"), None)
    if "atrium" in words:
        return (_CAT_STRUCTURE, ("59652004", "Atrium"), None)

    # Vessels precede bones and organs so iliac_artery or pulmonary_artery stay vascular.
    if words & {"aorta", "aortic"}:
        return (_CAT_STRUCTURE, ("15825003", "Aorta"), None)
    if "portal" in words and words & {"vein", "venous"}:
        return (_CAT_STRUCTURE, ("32764006", "Portal vein"), None)
    if ("inferior" in words and {"vena", "cava"} <= words) or "ivc" in words:
        return (_CAT_STRUCTURE, ("64131007", "Inferior vena cava"), None)
    if ("superior" in words and {"vena", "cava"} <= words) or "svc" in words:
        return (_CAT_STRUCTURE, ("48345005", "Superior vena cava"), None)
    if "pulmonary" in words and words & {"artery", "arteries"}:
        return (_CAT_STRUCTURE, ("81040000", "Pulmonary artery"), laterality)
    if {"sterno", "thyroid"} <= words:
        words.remove("thyroid")
        words.add("muscle")
    if {"spinal", "cord"} <= words:
        words.add("spinalcord")
    if {"vertebral", "column"} <= words:
        words.add("spine")
    if any(_VERTEBRA_RE.fullmatch(token) for token in tokens):
        words.add("vertebra")
    if words & {"bowel", "intestine"}:
        if "large" in words:
            words.add("largebowel")
        if "small" in words:
            words.add("smallbowel")
    for aliases, category, code, paired in _ANATOMY:
        if not words.isdisjoint(aliases):
            return category, code, laterality if paired else None
    return _CAT_STRUCTURE, _CAT_STRUCTURE, laterality


def terminology_for_label(name: str) -> TerminologyInfo | None:
    """Leave unknown segments uncoded instead of assigning a generic anatomy type."""
    category, kind, side = _classify_label(name)
    if kind == _CAT_STRUCTURE:
        return None
    return TerminologyInfo(*category, *kind, *(side or (None, None)))
