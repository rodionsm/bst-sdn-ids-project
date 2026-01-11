import glob
import xml.etree.ElementTree as ET
import pandas as pd

def load_iscx_xml(xml_dir: str, limit=None) -> pd.DataFrame:
    rows = []
    files = sorted(glob.glob(f"{xml_dir}/*.xml"))
    assert files, f"No XML files found in {xml_dir}"

    bad_files = []

    for f in files:
        print("Parsing:", f)
        try:
            for event, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("Flows"):
                    row = {c.tag: (c.text or "").strip() for c in elem}
                    rows.append(row)
                    elem.clear()

                    if limit and len(rows) >= limit:
                        print("Reached limit:", limit)
                        print("Bad files skipped:", bad_files)
                        return pd.DataFrame(rows)

        except ET.ParseError as e:
            print(f"!! Skipping bad XML file: {f}")
            print("   Reason:", e)
            bad_files.append(f)
            continue

    print("Bad files skipped:", bad_files)
    return pd.DataFrame(rows)

