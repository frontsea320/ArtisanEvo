
import pkg_resources
import sys

def check_requirements(req_file):
    with open(req_file, 'r') as f:
        lines = f.readlines()
    
    missing = []
    installed = {pkg.key for pkg in pkg_resources.working_set}
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        
        # approximate parsing for "package==version" or "package"
        if 'git+' in line or 'http' in line:
            # Skip git/url requirements for simple name check, or try to extract name
            # This is heuristics based
            continue
            
        pkg_name = line.split('==')[0].split('>=')[0].split('<')[0].split('@')[0].strip()
        if pkg_name.lower() not in installed:
            missing.append(pkg_name)
            
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        sys.exit(1)
    else:
        print("All standard packages from requirements.txt are installed.")
        sys.exit(0)

if __name__ == "__main__":
    check_requirements('requirements.txt')
