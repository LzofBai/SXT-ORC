import json
import os

# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))

# JSON文件路径
json_file = os.path.join(script_dir, "testoutput", "03da117822d722aa5b7b958b1c2598ce.json")

with open(json_file, "r", encoding="utf-8") as f:
    data = json.load(f)

required_top_fields = ["version", "image_info", "detection_summary", "text_regions", "analysis_metadata", "extensibility"]
print("Top-level fields check:")
for field in required_top_fields:
    status = "OK" if field in data else "MISSING"
    print(f"  {field}: {status}")

if data.get("text_regions"):
    r = data["text_regions"][0]
    required_region_fields = ["region_id", "bbox", "text_content", "font_classification", "confidence_scores", "metadata"]
    print("\nRegion structure check:")
    for field in required_region_fields:
        status = "OK" if field in r else "MISSING"
        print(f"  {field}: {status}")
    
    conf = r.get("confidence_scores", {})
    print("\nConfidence scores fields:")
    for key in ["overall", "type_detection", "font_family", "text_recognition"]:
        print(f"  {key}: {conf.get(key, 'MISSING')}")

    print("\nStyle attributes:")
    font_class = r.get("font_classification", {})
    style = font_class.get("style_attributes", {})
    for attr in ["weight", "slant", "width"]:
        print(f"  {attr}: {style.get(attr, 'MISSING')}")
else:
    print("\n警告: text_regions 为空，跳过区域结构检查")

print("\nFont types found:")
types = {}
for r in data["text_regions"]:
    t = r["font_classification"]["type"]
    types[t] = types.get(t, 0) + 1
for t, count in types.items():
    print(f"  {t}: {count}")

print("\nFont families found:")
families = {}
for r in data["text_regions"]:
    f = r["font_classification"]["primary_family"]
    families[f] = families.get(f, 0) + 1
for f, count in sorted(families.items()):
    print(f"  {f}: {count}")
