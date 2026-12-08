"""Version-local evaluation bootstrap and the user's fixed benchmark selection."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
VENDOR=HERE/"vendor"
MAIN=HERE.parents[2]
sys.dont_write_bytecode=True
sys.path[:]=[str(HERE),str(VENDOR),str(MAIN),*(p for p in sys.path if p not in {str(HERE),str(VENDOR),str(MAIN)})]

SELECTED_DATASETS=(
    ("long_forecast","ETTh1"),("long_forecast","ETTm1"),("long_forecast","weather"),
    ("classification","PenDigits"),("classification","GunPoint"),("classification","ArticularyWordRecognition"),
    ("anomaly","135_UCR_Anomaly_InternalBleeding16_1200_4187_4199"),
    ("anomaly","027_UCR_Anomaly_DISTORTEDInternalBleeding16_1200_4187_4199"),
    ("anomaly","034_UCR_Anomaly_DISTORTEDInternalBleeding6_1500_3474_3629"),
)


def select_groups(cache):
    groups=tuple(cache.manifest["groups"])
    selected=[]
    for kind,name in SELECTED_DATASETS:
        matches=[g for g in groups if g["kind"]==kind and g["dataset_id"].casefold()==name.casefold()
                 and (kind!="anomaly" or g.get("family")=="KDD21")]
        if len(matches)!=1:
            raise ValueError(f"Expected exactly one cache group for {kind}/{name}, found {len(matches)}")
        selected.append(matches[0])
    return selected


from checkpoint_adapter import load_checkpoint
