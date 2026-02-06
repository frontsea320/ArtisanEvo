
import json
import os

path = '/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/ArtisanEvo/output/complexdata_part_00/run_1/prompt_0/evolution_log.json'

with open(path, 'r') as f:
    data = json.load(f)

print(f"List length: {len(data)}")
for i, item in enumerate(data):
    print(f"Index {i}: Generation {item.get('generation')}, ID {item.get('individual_id')}, Source {item.get('source')}")
