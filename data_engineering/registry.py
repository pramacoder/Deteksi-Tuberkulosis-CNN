"""
Master Dataset Registry for Multi-Domain X-Ray Data Engineering (Groups A, B, C, D).

Defines canonical metadata, source endpoints, authentication requirements,
known cross-source overlap relationships (critical for leakage prevention),
and unified label taxonomies across all 14 public repositories.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SourceEndpoint:
    provider: str          # kaggle | kaggle_competition | mendeley | github | figshare | physionet | nih_box | stanford
    identifier: str        # slug / dataset_id / repo / article_id
    url: str
    api_url: Optional[str] = None
    version: Optional[str] = None
    auth_required: bool = False
    auth_notes: str = ""


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    name: str
    group: str                                # A | B | C | D
    group_label: str
    anatomical_domain: str                    # thoracic | musculoskeletal
    task_types: List[str]                     # classification | multi_label | segmentation | object_detection
    project_tracks: List[int]                 # 1..5
    sources: List[SourceEndpoint]
    expected_image_count: int
    est_size_gb: float
    canonical_labels: List[str]
    has_patient_id: bool
    has_projection_meta: bool                 # AP / PA / Lateral
    has_masks: bool = False
    has_bboxes: bool = False
    known_overlap_with: List[str] = field(default_factory=list)
    overlap_notes: str = ""
    audit_priorities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


MASTER_REGISTRY: List[DatasetSpec] = [
    # =========================================================================
    # GROUP A: X-Ray Paru-Paru (Multi-Penyakit & TB)
    # =========================================================================
    DatasetSpec(
        dataset_id="tb_qatar_dhaka",
        name="Tuberculosis (TB) Chest X-ray Database (Qatar Univ & Dhaka Univ)",
        group="A",
        group_label="Multi-Disease Lung & TB",
        anatomical_domain="thoracic",
        task_types=["classification"],
        project_tracks=[1, 2],
        sources=[
            SourceEndpoint(
                provider="kaggle",
                identifier="tawsifurrahman/tuberculosis-tb-chest-xray-dataset",
                url="https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset",
                api_url="https://www.kaggle.com/api/v1/datasets/view/tawsifurrahman/tuberculosis-tb-chest-xray-dataset",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials (kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)",
            ),
        ],
        expected_image_count=4200,  # 700 TB public + 3500 Normal (2800 additional via NIAID portal)
        est_size_gb=0.70,
        canonical_labels=["Normal", "Tuberculosis"],
        has_patient_id=False,
        has_projection_meta=False,
        known_overlap_with=[
            "pulmonary_montgomery_shenzhen",
            "rsna_pneumonia_detection",
            "covid19_radiography",
            "shenzhen_montgomery_masks",
        ],
        overlap_notes=(
            "Normal class draws heavily from RSNA Pneumonia (non-pneumonia) and NLM (Montgomery/Shenzhen). "
            "TB class combines NLM, Belarus TB Portal, and NIAID. High risk of duplicate leakage if merged without pHash."
        ),
        audit_priorities=[
            "pHash/dHash deduplication against RSNA, Montgomery/Shenzhen, and COVID-19 Radiography",
            "Sub-source stratification (NLM vs Belarus vs NIAID vs RSNA)",
            "Per-sub-source blur check (Belarus TB images have lower Laplacian variance)",
        ],
    ),
    DatasetSpec(
        dataset_id="pulmonary_montgomery_shenzhen",
        name="Pulmonary Chest X-Ray Abnormalities (Montgomery County & Shenzhen)",
        group="A",
        group_label="Multi-Disease Lung & TB",
        anatomical_domain="thoracic",
        task_types=["classification"],
        project_tracks=[1, 2],
        sources=[
            SourceEndpoint(
                provider="kaggle",
                identifier="kmader/pulmonary-chest-xray-abnormalities",
                url="https://www.kaggle.com/datasets/kmader/pulmonary-chest-xray-abnormalities",
                api_url="https://www.kaggle.com/api/v1/datasets/view/kmader/pulmonary-chest-xray-abnormalities",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials",
            ),
        ],
        expected_image_count=800,  # 138 Montgomery + 662 Shenzhen
        est_size_gb=4.09,
        canonical_labels=["Normal", "Tuberculosis"],
        has_patient_id=True,
        has_projection_meta=True,  # Primarily PA
        known_overlap_with=["tb_qatar_dhaka", "shenzhen_montgomery_masks"],
        overlap_notes=(
            "Directly shares NLM Montgomery & Shenzhen images with tb_qatar_dhaka and shenzhen_montgomery_masks. "
            "Must match/deduplicate by filename stem (MCUCXR_ / CHNCXR_) and perceptual hash."
        ),
        audit_priorities=[
            "Extract clinical metadata (age, sex, findings) from ClinicalReadings text files",
            "Deduplicate against tb_qatar_dhaka and align paired masks with shenzhen_montgomery_masks",
        ],
    ),
    DatasetSpec(
        dataset_id="guangzhou_pneumonia",
        name="Chest X-Ray Images (Pneumonia) - Guangzhou Women & Children's Medical Center",
        group="A",
        group_label="Multi-Disease Lung & TB",
        anatomical_domain="thoracic",
        task_types=["classification"],
        project_tracks=[1, 2],
        sources=[
            SourceEndpoint(
                provider="mendeley",
                identifier="rscbjbr9sj",
                version="2",
                url="https://data.mendeley.com/datasets/rscbjbr9sj/2",
                api_url="https://data.mendeley.com/public-api/datasets/rscbjbr9sj?version=2",
                auth_required=False,
                auth_notes="Public direct download via Mendeley Data API (no login required)",
            ),
            SourceEndpoint(
                provider="kaggle",
                identifier="paultimothymooney/chest-xray-pneumonia",
                url="https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia",
                api_url="https://www.kaggle.com/api/v1/datasets/view/paultimothymooney/chest-xray-pneumonia",
                auth_required=True,
                auth_notes="Kaggle mirror of Guangzhou pediatric X-ray subset",
            ),
        ],
        expected_image_count=5863,
        est_size_gb=1.15,  # ChestXRay2017.zip via Mendeley public API (Kaggle mirror is 2.29 GB)
        canonical_labels=["Normal", "Pneumonia_Bacterial", "Pneumonia_Viral"],
        has_patient_id=True,   # Encoded in filenames like person100_bacteria_475.jpeg
        has_projection_meta=False,
        known_overlap_with=["covid19_radiography"],
        overlap_notes=(
            "PEDIATRIC COHORT (ages 1-5)! Severe demographic/anatomical domain shift when merged with adult TB/COVID datasets. "
            "Also overlaps with Viral Pneumonia subset inside covid19_radiography."
        ),
        audit_priorities=[
            "Parse patient_id from filename (personXXXX_*) to prevent patient-level split leakage",
            "Flag pediatric age cohort so model does not learn 'small ribcage = Pneumonia' shortcut!",
            "Deduplicate Viral Pneumonia images against covid19_radiography via pHash",
        ],
    ),
    DatasetSpec(
        dataset_id="covid19_radiography",
        name="COVID-19 Radiography Database (Qatar Univ & Dhaka Univ)",
        group="A",
        group_label="Multi-Disease Lung & TB",
        anatomical_domain="thoracic",
        task_types=["classification", "segmentation"],
        project_tracks=[1, 2],
        sources=[
            SourceEndpoint(
                provider="kaggle",
                identifier="tawsifurrahman/covid19-radiography-database",
                url="https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database",
                api_url="https://www.kaggle.com/api/v1/datasets/view/tawsifurrahman/covid19-radiography-database",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials",
            ),
        ],
        expected_image_count=21165,  # 3616 COVID + 10192 Normal + 6012 Lung_Opacity + 1345 Viral Pneumonia (+ masks)
        est_size_gb=0.80,
        has_masks=True,
        canonical_labels=["Normal", "COVID-19", "Lung_Opacity", "Pneumonia_Viral"],
        has_patient_id=False,
        has_projection_meta=False,
        known_overlap_with=["tb_qatar_dhaka", "guangzhou_pneumonia", "rsna_pneumonia_detection"],
        overlap_notes=(
            "Normal & Lung_Opacity classes draw heavily from RSNA Pneumonia; Viral Pneumonia draws from Guangzhou Pneumonia. "
            "Includes Excel metadata files mapping each image to its upstream URL/source."
        ),
        audit_priorities=[
            "Ingest *.metadata.xlsx files to recover upstream sub_source URLs",
            "Strict pHash/dHash deduplication against guangzhou_pneumonia, tb_qatar_dhaka, and rsna_pneumonia_detection",
            "Verify 1:1 image-to-lung-mask alignment",
        ],
    ),
    DatasetSpec(
        dataset_id="mendeley_tb_2024",
        name="Dataset of Tuberculosis Chest X-rays Images (Mendeley 2024)",
        group="A",
        group_label="Multi-Disease Lung & TB",
        anatomical_domain="thoracic",
        task_types=["classification"],
        project_tracks=[1, 2],
        sources=[
            SourceEndpoint(
                provider="mendeley",
                identifier="8j2g3csprk",
                version="2",
                url="https://data.mendeley.com/datasets/8j2g3csprk/2",
                api_url="https://data.mendeley.com/public-api/datasets/8j2g3csprk?version=2",
                auth_required=False,
                auth_notes="Public direct download via Mendeley Data API (no login required)",
            ),
        ],
        expected_image_count=3008,  # 2494 TB + 514 Normal (matches existing repo Mendeley source)
        est_size_gb=0.03,  # Live Mendeley API size: 29.45 MB (28.09 MB)
        canonical_labels=["Normal", "Tuberculosis"],
        has_patient_id=False,
        has_projection_meta=False,
        known_overlap_with=[],
        overlap_notes=(
            "Single-hospital JPG (~256x256) cohort heavily skewed to TB (83%). "
            "Known Clever Hans resolution/JPEG artifact bias when merged naively with 512x512 PNG datasets."
        ),
        audit_priorities=[
            "Standardize resolution (resize to 224/256 BEFORE CLAHE) to prevent JPEG grid shortcut",
            "2D stratification (label x source) and domain-balanced sample weighting",
        ],
    ),

    # =========================================================================
    # GROUP B: Segmentasi & Lokalisasi Paru-Paru (Masks & Bounding Boxes)
    # =========================================================================
    DatasetSpec(
        dataset_id="shenzhen_montgomery_masks",
        name="Chest Xray Masks and Labels (Shenzhen & Montgomery Masks)",
        group="B",
        group_label="Lung Segmentation & Localization",
        anatomical_domain="thoracic",
        task_types=["segmentation"],
        project_tracks=[2],
        sources=[
            SourceEndpoint(
                provider="kaggle",
                identifier="nikhilpandey360/chest-xray-masks-and-labels",
                url="https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels",
                api_url="https://www.kaggle.com/api/v1/datasets/view/nikhilpandey360/chest-xray-masks-and-labels",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials",
            ),
        ],
        expected_image_count=704,
        est_size_gb=9.60,
        has_masks=True,
        canonical_labels=["Lung_Mask"],
        has_patient_id=True,
        has_projection_meta=True,
        known_overlap_with=["pulmonary_montgomery_shenzhen", "tb_qatar_dhaka"],
        overlap_notes="Uses the exact same Montgomery & Shenzhen X-ray images with binary left/right lung masks.",
        audit_priorities=[
            "Verify exact image-mask filename pairing (note '_mask' suffix differences between Shenzhen & Montgomery)",
            "Check mask foreground ratio (flag empty or inverted masks)",
        ],
    ),
    DatasetSpec(
        dataset_id="v7labs_covid_segmentation",
        name="V7 Labs COVID-19 & Pneumonia Lung Segmentation Dataset",
        group="B",
        group_label="Lung Segmentation & Localization",
        anatomical_domain="thoracic",
        task_types=["segmentation", "classification"],
        project_tracks=[1, 2],
        sources=[
            SourceEndpoint(
                provider="github",
                identifier="v7labs/covid-19-xray-dataset",
                url="https://github.com/v7labs/covid-19-xray-dataset",
                api_url="https://api.github.com/repos/v7labs/covid-19-xray-dataset",
                auth_required=False,
                auth_notes="Public GitHub repository (annotations in JSON; images linked via Darwin/S3 URLs)",
            ),
        ],
        expected_image_count=6500,
        est_size_gb=0.23,  # Live GitHub repo size: 231.50 MB (annotations + scripts; full images fetched separately)
        has_masks=True,
        canonical_labels=["Normal", "COVID-19", "Pneumonia_Viral", "Pneumonia_Bacterial", "Lung_Mask", "Medical_Device"],
        has_patient_id=True,
        has_projection_meta=True,  # AP/PA metadata available
        known_overlap_with=["guangzhou_pneumonia", "covid19_radiography", "nih_chestxray14"],
        overlap_notes=(
            "Aggregates X-rays from multiple public COVID/Pneumonia repos and adds pixel-level lung polygons "
            "+ medical device tags (pacemaker/tubes). Must deduplicate image hashes before merging with Group A."
        ),
        audit_priorities=[
            "Parse Darwin JSON polygon annotations for lung masks and medical device flags",
            "Audit AP vs PA projection and medical-device confounding rates per class",
        ],
    ),
    DatasetSpec(
        dataset_id="rsna_pneumonia_detection",
        name="RSNA Pneumonia Detection Challenge",
        group="B",
        group_label="Lung Segmentation & Localization",
        anatomical_domain="thoracic",
        task_types=["object_detection", "classification"],
        project_tracks=[1, 4],
        sources=[
            SourceEndpoint(
                provider="kaggle_competition",
                identifier="rsna-pneumonia-detection-challenge",
                url="https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data",
                api_url="https://www.kaggle.com/c/rsna-pneumonia-detection-challenge",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials AND accepting competition rules on Kaggle website",
            ),
        ],
        expected_image_count=26684,
        est_size_gb=3.70,
        has_bboxes=True,
        canonical_labels=["Normal", "Lung_Opacity", "No_Lung_Opacity_Not_Normal"],
        has_patient_id=True,
        has_projection_meta=True,  # Embedded in DICOM ViewPosition tag (AP/PA)
        known_overlap_with=["nih_chestxray14", "tb_qatar_dhaka", "covid19_radiography"],
        overlap_notes=(
            "RSNA images are a curated subset of NIH ChestX-ray14 (DICOM format) re-annotated with opacity bounding boxes. "
            "Also reused as Normal/Lung_Opacity in tb_qatar_dhaka and covid19_radiography."
        ),
        audit_priorities=[
            "Extract DICOM metadata (PatientID, ViewPosition AP/PA, PatientAge, PatientSex)",
            "Validate bounding box coordinates (x, y, width, height) within image bounds",
            "Cross-check against NIH ChestX-ray14 and Group A via pHash",
        ],
    ),

    # =========================================================================
    # GROUP C: Multi-Label Skala Besar (14+ Penyakit Toraks)
    # =========================================================================
    DatasetSpec(
        dataset_id="nih_chestxray14",
        name="NIH Chest X-ray Dataset (ChestX-ray14)",
        group="C",
        group_label="Large-Scale Multi-Label Thoracic",
        anatomical_domain="thoracic",
        task_types=["multi_label", "object_detection"],
        project_tracks=[3, 4],
        sources=[
            SourceEndpoint(
                provider="kaggle",
                identifier="nih-chest-xrays/data",
                url="https://www.kaggle.com/datasets/nih-chest-xrays/data",
                api_url="https://www.kaggle.com/api/v1/datasets/view/nih-chest-xrays/data",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials (~45 GB compressed)",
            ),
            SourceEndpoint(
                provider="nih_box",
                identifier="ChestXray-NIHCC",
                url="https://nihcc.app.box.com/v/ChestXray-NIHCC",
                auth_required=False,
                auth_notes="Official NIH Box repository (public direct links for Data_Entry_2017.csv & tarballs)",
            ),
        ],
        expected_image_count=112120,  # 30,805 unique patients
        est_size_gb=45.0,
        has_bboxes=True,  # BBox_List_2017.csv (~984 annotated boxes)
        canonical_labels=[
            "No_Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
            "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
            "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
        ],
        has_patient_id=True,
        has_projection_meta=True,  # AP / PA in Data_Entry_2017.csv
        known_overlap_with=["rsna_pneumonia_detection", "v7labs_covid_segmentation"],
        overlap_notes=(
            "Single patients frequently have multiple follow-up scans (avg 3.6 images/patient). "
            "STRICT patient-level split (Patient ID) is mandatory; also use official train_val_list/test_list."
        ),
        audit_priorities=[
            "Strict Patient ID grouping before split (30,805 patients across 112,120 scans)",
            "Audit AP vs PA projection imbalance per pathology (e.g. Effusion/Edema skew heavily to AP)",
            "Note NLP-extracted label noise (~10%) documented in literature",
        ],
    ),
    DatasetSpec(
        dataset_id="chexpert_small",
        name="CheXpert-v1.0-small (Stanford)",
        group="C",
        group_label="Large-Scale Multi-Label Thoracic",
        anatomical_domain="thoracic",
        task_types=["multi_label"],
        project_tracks=[3],
        sources=[
            SourceEndpoint(
                provider="kaggle",
                identifier="ashery/chexpert",
                url="https://www.kaggle.com/datasets/ashery/chexpert",
                api_url="https://www.kaggle.com/api/v1/datasets/view/ashery/chexpert",
                auth_required=True,
                auth_notes="Requires Kaggle API credentials (~11 GB)",
            ),
        ],
        expected_image_count=224316,
        est_size_gb=11.0,
        canonical_labels=[
            "No_Finding", "Enlarged_Cardiomediastinum", "Cardiomegaly", "Lung_Opacity",
            "Lung_Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
            "Pneumothorax", "Pleural_Effusion", "Pleural_Other", "Fracture", "Support_Devices",
        ],
        has_patient_id=True,       # Extracted from path: train/patient00001/study1/...
        has_projection_meta=True,  # Frontal (AP/PA) vs Lateral
        known_overlap_with=[],
        overlap_notes=(
            "Contains uncertain labels (-1) and blank/NaN values alongside 0/1. "
            "Includes Lateral views — must filter or explicitly encode Frontal (AP/PA) vs Lateral!"
        ),
        audit_priorities=[
            "Parse patient_id and study_id from directory path for strict patient-level split",
            "Define explicit uncertainty policy (U-Ones, U-Zeros, or U-Ignore) during EDA",
            "Filter or separate Lateral views vs AP/PA frontal views",
            "Check Support_Devices correlation with Pneumothorax (classic chest-tube shortcut!)",
        ],
    ),
    DatasetSpec(
        dataset_id="vindr_cxr",
        name="VinDr-CXR (PhysioNet)",
        group="C",
        group_label="Large-Scale Multi-Label Thoracic",
        anatomical_domain="thoracic",
        task_types=["multi_label", "object_detection"],
        project_tracks=[3, 4],
        sources=[
            SourceEndpoint(
                provider="physionet",
                identifier="vindr-cxr",
                version="1.0.0",
                url="https://physionet.org/content/vindr-cxr/1.0.0/",
                api_url="https://physionet.org/content/vindr-cxr/1.0.0/",
                auth_required=True,
                auth_notes="Requires free PhysioNet credentialed account & DUA signature (18k DICOMs, ~190 GB raw; Kaggle 512px mirrors exist)",
            ),
        ],
        expected_image_count=18000,
        est_size_gb=190.0,
        has_bboxes=True,
        canonical_labels=[
            "No_Finding", "Aortic_Enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
            "Consolidation", "ILD", "Infiltration", "Lung_Opacity", "Nodule_Mass",
            "Other_Lesion", "Pleural_Effusion", "Pleural_Thickening", "Pneumothorax",
            "Pulmonary_Fibrosis", "Tuberculosis", "COPD", "Lung_Tumor", "Pneumonia",
        ],
        has_patient_id=True,
        has_projection_meta=True,
        known_overlap_with=[],
        overlap_notes=(
            "Multi-radiologist consensus annotations (3-5 radiologists per image). "
            "Multiple rows per image_id in train.csv require Weighted Boxes Fusion (WBF) or consensus aggregation."
        ),
        audit_priorities=[
            "Aggregate multi-radiologist annotations (rad_id) via majority vote / WBF",
            "Verify DICOM photometric interpretation (MONOCHROME1 vs MONOCHROME2 inversion bug!)",
        ],
    ),

    # =========================================================================
    # GROUP D: X-Ray Non-Toraks (Tulang / Ortopedi)
    # =========================================================================
    DatasetSpec(
        dataset_id="mura_stanford",
        name="MURA (Musculoskeletal Radiographs - Stanford)",
        group="D",
        group_label="Orthopedic / Non-Thoracic Bone X-Ray",
        anatomical_domain="musculoskeletal",
        task_types=["classification"],
        project_tracks=[5],
        sources=[
            SourceEndpoint(
                provider="stanford",
                identifier="MURA-v1.1",
                url="https://stanfordmlgroup.github.io/competitions/mura/",
                auth_required=True,
                auth_notes="Official Stanford download (HTTP 200 live; requires academic data use form). Note: legacy Kaggle slug cjinny/mura returned HTTP 404 on live audit.",
            ),
            SourceEndpoint(
                provider="kaggle",
                identifier="cjinny/mura",
                url="https://www.kaggle.com/datasets/cjinny/mura",
                api_url="https://www.kaggle.com/api/v1/datasets/view/cjinny/mura",
                auth_required=True,
                auth_notes="DEPRECATED/404 mirror detected during live audit; check active community MURA mirrors on Kaggle if needed.",
            ),
        ],
        expected_image_count=40561,
        est_size_gb=3.30,
        canonical_labels=["Normal", "Abnormal"],
        has_patient_id=True,   # Path structure: XR_ELBOW/patient00011/study1_negative/image1.png
        has_projection_meta=False,
        known_overlap_with=[],
        overlap_notes=(
            "7 distinct upper-extremity body regions (ELBOW, FINGER, FOREARM, HAND, HUMERUS, SHOULDER, WRIST). "
            "Study-level labels shared across multiple views of same patient/study."
        ),
        audit_priorities=[
            "Parse anatomical region (XR_*) and patient_id from path for strict patient-level split",
            "Stratify across both anatomical region AND Normal/Abnormal status",
        ],
    ),
    DatasetSpec(
        dataset_id="fracatlas",
        name="FracAtlas (Musculoskeletal Fracture Detection)",
        group="D",
        group_label="Orthopedic / Non-Thoracic Bone X-Ray",
        anatomical_domain="musculoskeletal",
        task_types=["classification", "object_detection", "segmentation"],
        project_tracks=[5],
        sources=[
            SourceEndpoint(
                provider="figshare",
                identifier="22363012",
                url="https://figshare.com/articles/dataset/The_dataset/22363012",
                api_url="https://api.figshare.com/v2/articles/22363012",
                auth_required=False,
                auth_notes="Public direct download via Figshare REST API v2 (no login required, ~350 MB)",
            ),
            SourceEndpoint(
                provider="kaggle",
                identifier="mahmudulhasantasin/fracatlas-original-dataset",
                url="https://www.kaggle.com/datasets/mahmudulhasantasin/fracatlas-original-dataset",
                api_url="https://www.kaggle.com/api/v1/datasets/view/mahmudulhasantasin/fracatlas-original-dataset",
                auth_required=True,
                auth_notes="Kaggle mirror of FracAtlas",
            ),
        ],
        expected_image_count=4083,
        est_size_gb=0.35,
        has_masks=True,
        has_bboxes=True,
        canonical_labels=["Non_Fractured", "Fractured"],
        has_patient_id=False,
        has_projection_meta=True,  # Frontal / Lateral in dataset.csv
        known_overlap_with=[],
        overlap_notes=(
            "Severe class imbalance (~717 fractured vs ~3,366 non-fractured, ~17.5% positive). "
            "Contains hand, leg, hip, shoulder regions with COCO, Pascal VOC, and YOLO annotations."
        ),
        audit_priorities=[
            "Audit dataset.csv region flags (hand, leg, hip, shoulder) and frontal/lateral view",
            "Validate YOLO/COCO bbox & polygon annotation integrity against fractured image list",
        ],
    ),
    DatasetSpec(
        dataset_id="mendeley_bone_fracture",
        name="X-ray Bone Fracture Dataset (Mendeley)",
        group="D",
        group_label="Orthopedic / Non-Thoracic Bone X-Ray",
        anatomical_domain="musculoskeletal",
        task_types=["classification"],
        project_tracks=[5],
        sources=[
            SourceEndpoint(
                provider="mendeley",
                identifier="8d9kn57pdj",
                version=None,
                url="https://data.mendeley.com/datasets/8d9kn57pdj",
                api_url="https://data.mendeley.com/public-api/datasets/8d9kn57pdj",
                auth_required=False,
                auth_notes="Public direct download via Mendeley Data API (no login required)",
            ),
        ],
        expected_image_count=1000,
        est_size_gb=1.96,  # Live Mendeley API size: 2,102,529,928 bytes (includes augmented set!)
        canonical_labels=["Simple_Fracture", "Comminuted_Fracture", "Normal"],
        has_patient_id=False,
        has_projection_meta=False,
        known_overlap_with=[],
        overlap_notes=(
            "Hospital radiograph collection focused on fracture sub-types (Simple vs Comminuted). "
            "AUDIT CATCH: Mendeley description confirms an extensive set of pre-augmented images is bundled — "
            "MUST separate raw vs augmented folders before splitting to prevent catastrophic data leakage!"
        ),
        audit_priorities=[
            "Audit class balance, resolution distribution, and check for near-duplicate augmented copies",
            "Cross-check pHash against FracAtlas before merging orthopedic datasets",
        ],
    ),
]


# Known cross-source leakage / overlap risk matrix for pre-EDA auditing
OVERLAP_MATRIX: List[Dict[str, str]] = [
    {
        "source_a": "tb_qatar_dhaka",
        "source_b": "pulmonary_montgomery_shenzhen",
        "risk": "CRITICAL",
        "reason": "Direct image reuse of NLM Montgomery (138) & Shenzhen (662) scans.",
        "mitigation": "Deduplicate by pHash (Hamming <= 6) & stem matching before train/val/test split.",
    },
    {
        "source_a": "pulmonary_montgomery_shenzhen",
        "source_b": "shenzhen_montgomery_masks",
        "risk": "CRITICAL",
        "reason": "Same underlying X-ray images (with vs without binary lung masks).",
        "mitigation": "Join as 1:1 image+mask pairs rather than treating as independent samples.",
    },
    {
        "source_a": "tb_qatar_dhaka",
        "source_b": "covid19_radiography",
        "risk": "HIGH",
        "reason": "Both pull Normal scans from RSNA Pneumonia Challenge (~3,000+ overlapping Normals).",
        "mitigation": "pHash + dHash deduplication cluster grouping; keep one canonical copy per cluster.",
    },
    {
        "source_a": "guangzhou_pneumonia",
        "source_b": "covid19_radiography",
        "risk": "CRITICAL",
        "reason": "Viral Pneumonia class in COVID-19 Radiography is sourced directly from Guangzhou Pneumonia.",
        "mitigation": "Deduplicate via pHash and flag pediatric vs adult age domain mismatch.",
    },
    {
        "source_a": "rsna_pneumonia_detection",
        "source_b": "nih_chestxray14",
        "risk": "CRITICAL",
        "reason": "RSNA Pneumonia is an annotated DICOM subset derived directly from NIH ChestX-ray14.",
        "mitigation": "Never place matching RSNA & NIH images across train/test boundaries; deduplicate via pHash.",
    },
    {
        "source_a": "v7labs_covid_segmentation",
        "source_b": "covid19_radiography",
        "risk": "MEDIUM",
        "reason": "Both aggregate open COVID-19 X-ray repositories (e.g., ieee8023 / Cohen collection).",
        "mitigation": "Run pHash clustering across all thoracic datasets before finalizing splits.",
    },
]


def get_datasets_by_group(groups: Optional[List[str]] = None) -> List[DatasetSpec]:
    if not groups:
        return list(MASTER_REGISTRY)
    normalized = {g.strip().upper() for g in groups}
    return [ds for ds in MASTER_REGISTRY if ds.group.upper() in normalized]


def get_dataset_by_id(dataset_id: str) -> DatasetSpec:
    for ds in MASTER_REGISTRY:
        if ds.dataset_id == dataset_id:
            return ds
    raise KeyError(f"Unknown dataset_id: {dataset_id}")
