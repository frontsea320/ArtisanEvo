import json
import os
import numpy as np
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outpath",
        type = str,
        default = None,
        required=True,
        help = "read score from this path and output 3-in-1 scores",
    )
    parser.add_argument(
        "--data_path",
        type = str,
        default = "../examples/dataset",
        # required=True,
        help = "read prompts from this path",
    )
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    outpath=args.outpath
    if args.dataset_file:
         with open(args.dataset_file, 'r') as f:
            dataset_db = json.load(f)
    else:
        dataset_db = {}
        print("Warning: No dataset file provided, will default to 'complex' type for all.")

    # Load results
    blip_path = f'{outpath}/annotation_blip/vqa_result.json'
    det_path = f'{outpath}/labels/annotation_obj_detection_2d/vqa_result.json'
    clip_path = f'{outpath}/annotation_clip/vqa_result.json'
    
    if not os.path.exists(blip_path):
        print(f"Error: BLIP result not found at {blip_path}")
        return

    with open(blip_path, 'r') as f: #read attribute score (and metadata)
        attribute_result=json.load(f)
    
    spatial_result = []
    if os.path.exists(det_path):
        with open(det_path, 'r') as f:
            spatial_result=json.load(f)
    else:
        print("Warning: Spatial result not found, assuming 0.")

    action_result = []
    if os.path.exists(clip_path):
        with open(clip_path, 'r') as f: #read action score
            action_result=json.load(f)
    else:
        print("Warning: Action result not found, assuming 0.")

    # Map ID -> Score
    # Note: BLIP result has 'question_id'
    spatial_map = {int(i['question_id']): float(i['answer']) for i in spatial_result}
    action_map = {int(i['question_id']): float(i['answer']) for i in action_result}

    result = []
    total_scores_list = []

    # Iterate through BLIP results as the primary driver (it links ID to Image)
    for item in attribute_result:
        qid = int(item['question_id'])
        s_attr = float(item['answer'])
        
        # Determine prompt type from dataset
        image_path = item.get('image', '')
        if image_path:
            filename = os.path.basename(image_path)
            fname_prompt = filename.split('_')[0]
            
            # Lookup
            prompt_data = None
            if fname_prompt in dataset_db:
                prompt_data = dataset_db[fname_prompt]
            else:
                for k, v in dataset_db.items():
                    if k.strip().lower() == fname_prompt.strip().lower():
                        prompt_data = v
                        break
            
            prompt_type = "complex" # default
            if prompt_data:
                # Heuristic: Check non-empty dimensions
                has_spatial = False
                has_action = False
                
                # Check spatial ("spatial-relations")
                if "spatial-relations" in prompt_data:
                    val = prompt_data["spatial-relations"]
                    if val and isinstance(val, list) and len(val) > 0 and val[0].lower() != "none":
                        has_spatial = True
                    elif val and isinstance(val, str) and val.lower() != "none":
                         has_spatial = True

                # Check action ("Non-spatial-relations")
                if "Non-spatial-relations" in prompt_data:
                    val = prompt_data["Non-spatial-relations"]
                    if val and isinstance(val, list) and len(val) > 0 and val[0].lower() != "none":
                        has_action = True
                    elif val and isinstance(val, str) and val.lower() != "none":
                         has_action = True
                
                if has_spatial and not has_action:
                    prompt_type = "spatial"
                elif has_action and not has_spatial:
                    prompt_type = "action"
                # Else (Both or Neither) -> complex
        else:
             prompt_type = "complex"
        
        s_spatial = spatial_map.get(qid, 0.0)
        s_action = action_map.get(qid, 0.0)

        final_score = 0.0
        if prompt_type == "spatial":
            final_score = (s_spatial + s_attr) * 0.5
        elif prompt_type == "action":
            final_score = (s_action + s_attr) * 0.5
        else:
            final_score = (s_attr + s_spatial + s_action) / 3.0
        
        result.append({'question_id': qid, 'answer': final_score})
        total_scores_list.append(final_score)


    os.makedirs(f'{outpath}/annotation_3_in_1', exist_ok=True)
    with open(f'{outpath}/annotation_3_in_1/vqa_result.json', 'w') as f:
        json.dump(result,f)
    #calculate avg
    if len(total_scores_list) > 0:
        avg_score = sum(total_scores_list)/len(total_scores_list)
        print("avg score:", avg_score)
        with open(f'{outpath}/annotation_3_in_1/vqa_score.txt', 'w') as f:
            f.write("score avg:"+str(avg_score))
    else:
        print("avg score: 0")

if __name__ == '__main__':
    main()
