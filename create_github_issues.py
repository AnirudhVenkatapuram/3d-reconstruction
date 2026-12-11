#!/usr/bin/env python3
"""
Script to create GitHub issues for the NeRF + VGGT research project.

Usage:
    python create_github_issues.py --repo owner/repo --token GITHUB_TOKEN
    python create_github_issues.py --repo owner/repo --token-file .github_token

Requirements:
    pip install PyGithub
"""

import argparse
import sys
from typing import List, Dict, Optional
from github import Github, Auth
from github.GithubException import GithubException


# Issue data structure
ISSUES = [
    {
        "title": "Set up project repository structure and experiment tracking",
        "body": """Create a standardized directory structure for the project with folders for data (curated, real_world, wriva), scripts (preprocessing, training, evaluation), results, logs, and analysis. Set up experiment tracking using wandb or tensorboard so we can monitor training runs and compare experiments. Build a configuration management system that keeps track of different configs we try, and make sure everything is properly version-controlled with a good .gitignore. Also set up a docs folder or wiki structure where we can document our findings and share knowledge. The goal is to have a clean, organized repo that makes it easy for anyone to understand what we're doing and reproduce our work.""",
        "assignee": None,
        "labels": ["setup", "infrastructure"],
        "milestone": "Week 1"
    },
    {
        "title": "Create Python wrapper scripts for COLMAP pipeline",
        "body": """Build Python scripts that automate the COLMAP reconstruction pipeline - feature extraction, feature matching, sparse reconstruction, and optionally dense reconstruction. The scripts should handle errors gracefully and log failure modes so we can understand where COLMAP struggles with our real-world data. Test it on some sample datasets first to make sure the pipeline works end-to-end, then we can use it on WRIVA data. The wrapper should make it easy to run COLMAP with different parameters and capture all the outputs we need for downstream processing.""",
        "assignee": None,
        "labels": ["infrastructure", "colmap"],
        "milestone": "Week 2"
    },
    {
        "title": "Create data preprocessing pipeline for WRIVA dataset",
        "body": """Build scripts to download and organize the WRIVA Public Data, then convert it into formats that work with COLMAP and Nerfstudio. This means extracting frames from video inputs, normalizing EXIF orientations (since cameras can be oriented differently), and creating utilities to downscale images for quick testing. If camera intrinsics are missing from the metadata, implement some basic estimation. Add validation checks to make sure we have enough frames, reasonable resolutions, and that the data looks good before we try to reconstruct. Document the data structure and preprocessing steps so others can understand what we did.""",
        "assignee": None,
        "labels": ["preprocessing", "data"],
        "milestone": "Week 3"
    },
    {
        "title": "Establish baseline NeRF training pipeline with Nerfstudio",
        "body": """Set up a training pipeline using Nerfstudio's nerfacto model, starting with their sample datasets to make sure everything works, then extending to WRIVA subsets. Create a training script with configurable parameters so we can easily try different hyperparameters. Integrate it with our experiment tracking system (wandb or tensorboard) to log metrics automatically. Add checkpoint saving and resume functionality so we don't lose progress if training gets interrupted. Build a rendering pipeline that can generate novel views from the trained models, and document all the training parameters and hyperparameters we use.""",
        "assignee": None,
        "labels": ["training", "baseline", "nerf"],
        "milestone": "Week 5"
    },
    {
        "title": "Implement comprehensive evaluation metrics system",
        "body": """Build an evaluation system that computes all the metrics we need to compare NeRF and VGGT reconstructions. This includes standard metrics like PSNR, SSIM, and LPIPS, plus integrating DreamSim for view synthesis evaluation. If we have ground truth camera poses, add pose accuracy metrics. Also create depth completeness metrics to see how well each method reconstructs the full scene. Build visualization tools that let us compare metrics side-by-side, and create automated report generation so we can quickly see how different methods perform. The goal is to have a unified evaluation pipeline that works for both NeRF and VGGT outputs.""",
        "assignee": None,
        "labels": ["evaluation", "metrics"],
        "milestone": "Week 7"
    },
    {
        "title": "Create automated training and evaluation pipeline",
        "body": """Build a master script that runs the full pipeline end-to-end: data preprocessing, COLMAP reconstruction, training, and evaluation. Add functionality to run parameter sweeps so we can test different configurations automatically. Since we're on Rivanna, add support for parallel job submission so we can queue up multiple experiments. Create automated report generation that pulls together all the results, and build a comparison dashboard that makes it easy to see how different methods and configurations perform. Add error recovery and retry logic so the pipeline doesn't completely fail if one step has issues.""",
        "assignee": None,
        "labels": ["automation", "infrastructure"],
        "milestone": "Week 8"
    },
    {
        "title": "Set up VGGT and FastVGGT integration",
        "body": """Clone the VGGT and FastVGGT repositories and get them working in our environment. Review the documentation and paper implementations to understand how they work, and set up any necessary conda or virtual environments. Test them on some sample data to make sure the installation works and GPU compatibility is good. Document the installation process and requirements so others can reproduce it. Create wrapper scripts that make it easy to run VGGT and FastVGGT with our data, abstracting away some of the complexity.""",
        "assignee": None,
        "labels": ["setup", "vggt"],
        "milestone": "Week 2"
    },
    {
        "title": "Adapt VGGT pipeline for WRIVA dataset format",
        "body": """Figure out what input format VGGT expects and create a data conversion script that transforms WRIVA data into that format. This needs to handle multi-altitude camera configurations since WRIVA has ground-level, airborne, and security camera imagery. Test it on a WRIVA subset to make sure the conversion works and VGGT can process the data successfully. Document any transformations we need to do, and add validation checks to catch issues early. The goal is to make it seamless to run VGGT on our WRIVA data.""",
        "assignee": None,
        "labels": ["vggt", "data-integration"],
        "milestone": "Week 4"
    },
    {
        "title": "Train baseline VGGT models on WRIVA subsets",
        "body": """Train VGGT models on the same WRIVA subsets we use for the NeRF baseline so we can do a fair comparison. Figure out what training parameters work best for WRIVA data, and train both VGGT and FastVGGT models to see how they compare. Set up checkpoint saving and model management so we can track different training runs. Integrate with our experiment tracking system to log training metrics, memory usage, and convergence behavior. Generate initial reconstructions so we can start evaluating how well VGGT works on our data.""",
        "assignee": None,
        "labels": ["training", "vggt", "baseline"],
        "milestone": "Week 6"
    },
    {
        "title": "Extract and format VGGT outputs for evaluation",
        "body": """Extract camera poses, 3D reconstructions (meshes or point clouds), and rendered novel views from VGGT outputs so we can compare them with NeRF results. Format everything to match our NeRF evaluation pipeline so we can use the same metrics and visualization tools. Create some visualization tools specifically for VGGT reconstructions so we can see what it's producing. Make sure all the outputs are compatible with our metric evaluation system.""",
        "assignee": None,
        "labels": ["vggt", "evaluation"],
        "milestone": "Week 7"
    },
    {
        "title": "Conduct quantitative comparison: VGGT vs NeRF baselines",
        "body": """Run all our evaluation metrics on both VGGT and NeRF outputs and generate comparative plots and tables. Identify where each approach is strong and where it struggles. Build a visualization dashboard that lets us see side-by-side comparisons of reconstructions and metrics. Do some statistical analysis to see if the differences are significant. Put together a preliminary findings report that summarizes what we're seeing.""",
        "assignee": None,
        "labels": ["evaluation", "comparison"],
        "milestone": "Week 7-8"
    },
    {
        "title": "Scale VGGT to full WRIVA dataset and optimize performance",
        "body": """Figure out what the bottlenecks are in the VGGT pipeline when dealing with large scenes, and optimize memory usage and processing speed. Implement batch processing so we can handle multiple scenes efficiently. Profile the training and inference to see where time is being spent, and test on full WRIVA dataset subsets to make sure it can scale. Document the performance characteristics and limitations we discover, and compare the trade-offs between FastVGGT and regular VGGT in terms of speed vs quality.""",
        "assignee": None,
        "labels": ["vggt", "optimization", "scaling"],
        "milestone": "Week 9-10"
    },
    {
        "title": "Design and implement stress test framework",
        "body": """Create a systematic framework for stress-testing our reconstruction pipelines under various real-world constraints. Design test scenarios like reduced frame counts (50%, 25%, 10%), limited viewing angles, different altitude combinations, noise and blur, compression artifacts, and missing or corrupted camera intrinsics. Build data augmentation scripts that can create these degraded versions of our datasets, and create an automated test runner that executes all scenarios. Design a failure detection and logging system, and build visualization tools that help us understand where and why things fail.""",
        "assignee": None,
        "labels": ["testing", "failure-analysis"],
        "milestone": "Week 4"
    },
    {
        "title": "Execute stress tests and analyze failure modes",
        "body": """Run all the stress test scenarios on both NeRF and VGGT baseline models and document where and when they fail. Create a taxonomy of failure modes - categorize the different ways reconstructions can break down. Generate failure maps that overlay failure regions on the 3D space so we can see spatial patterns. Identify common failure patterns and quantify how reconstruction quality degrades under different conditions. Put together a failure analysis report with visualizations that make it clear what's happening.""",
        "assignee": None,
        "labels": ["testing", "failure-analysis"],
        "milestone": "Week 8"
    },
    {
        "title": "Research and prototype improvement method",
        "body": """Do a literature review of recent NeRF and 3D reconstruction papers, looking for methods that address the failure modes we've identified. Focus on things like cross-altitude feature matching, pose refinement using geo priors, frame quality scoring and filtering, and adaptive sampling strategies. Pick the most promising approach for our use case and design an implementation plan. Create an initial prototype architecture that we can build on.""",
        "assignee": None,
        "labels": ["research", "method-development"],
        "milestone": "Week 5-6"
    },
    {
        "title": "Implement improvement method prototype",
        "body": """Implement the improvement method we selected and integrate it into our reconstruction pipeline (either with COLMAP or directly with NeRF, depending on what makes sense). Create a configuration system so we can easily tune the method parameters. Add good logging and debugging capabilities so we can understand what it's doing. Test it on a small subset first to make sure it works, then we can scale it up. Document the implementation details.""",
        "assignee": None,
        "labels": ["method-development", "implementation"],
        "milestone": "Week 9"
    },
    {
        "title": "Evaluate improvement method against baselines",
        "body": """Run the improved method through all our stress test scenarios and compare the metrics against the NeRF and VGGT baselines. Do statistical significance testing to see if the improvements are real. Figure out which scenarios benefit most from the improvement, and also document cases where it doesn't help or makes things worse. Generate comparative visualizations and put together an evaluation report.""",
        "assignee": None,
        "labels": ["evaluation", "method-development"],
        "milestone": "Week 10"
    },
    {
        "title": "Create operational context analysis and recommendations",
        "body": """Translate our technical findings into practical guidance for mission rehearsal and disaster recovery contexts. Analyze the results from an operational perspective and create data collection recommendations - things like optimal camera overlap requirements, recommended elevation angles, and minimum frame counts for reliable reconstruction. Develop confidence indicators that can tell operators how reliable a reconstruction is. Create decision-making guidelines that help people choose the right method for their situation, and document the limitations and failure scenarios in a way that's accessible to non-technical users.""",
        "assignee": None,
        "labels": ["analysis", "documentation"],
        "milestone": "Week 11"
    },
    {
        "title": "Build failure mode visualization and reporting tools",
        "body": """Create visualization tools that help us understand and communicate failure modes and reconstruction quality. Build 3D visualizations that show failure regions in the scene, create heatmaps showing reconstruction confidence, and develop side-by-side comparison viewers. Build an interactive visualization dashboard that lets us explore the results, and create automated report generation that pulls everything together. Add tools for overlaying failure maps on the original imagery so we can see the spatial relationship between input quality and reconstruction failures.""",
        "assignee": None,
        "labels": ["visualization", "tools"],
        "milestone": "Week 8-9"
    },
    {
        "title": "Set up shared documentation and collaboration tools",
        "body": """Create a project README that gives a good overview and setup instructions for anyone who wants to understand or contribute to the project. Set up a docs folder or wiki where we can document our findings, common problems, and solutions. Establish a code review process so we can maintain code quality. Create issue templates for bugs, features, and experiments to make it easier to track work. Document team roles and responsibilities, and create a shared knowledge base for common problems we encounter.""",
        "assignee": None,
        "labels": ["documentation", "collaboration"],
        "milestone": "Week 1"
    },
    {
        "title": "Prepare final results synthesis and paper draft",
        "body": """Compile all our experimental results into a coherent narrative and prepare publication-ready materials. Create a unified results dashboard that shows everything we've learned. Write a paper draft with introduction and motivation, related work, methodology, experimental setup, results and analysis, and discussion and future work. Create presentation slides and prepare a video walkthrough of our results. Make sure everything is reproducible - document how to access the code, configs, and data.""",
        "assignee": None,
        "labels": ["documentation", "publication"],
        "milestone": "Week 12"
    }
]


def get_or_create_milestone(repo, milestone_name: str):
    """Get existing milestone or create a new one."""
    milestones = list(repo.get_milestones(state="open"))
    for milestone in milestones:
        if milestone.title == milestone_name:
            return milestone
    
    # Create new milestone
    return repo.create_milestone(
        title=milestone_name,
        state="open"
    )


def get_or_create_label(repo, label_name: str, color: str = "0e8a16"):
    """Get existing label or create a new one."""
    try:
        labels = list(repo.get_labels())
        for label in labels:
            if label.name == label_name:
                return label
    except:
        pass
    
    # Create new label
    try:
        return repo.create_label(name=label_name, color=color)
    except GithubException as e:
        if e.status == 422:  # Label already exists
            return [l for l in repo.get_labels() if l.name == label_name][0]
        raise


def create_issues(repo, issues: List[Dict], dry_run: bool = False):
    """Create all issues in the repository."""
    created = []
    skipped = []
    errors = []
    
    # Color scheme for labels
    label_colors = {
        "setup": "0e8a16",
        "infrastructure": "0e8a16",
        "preprocessing": "1d76db",
        "data": "1d76db",
        "training": "fbca04",
        "baseline": "fbca04",
        "nerf": "fbca04",
        "vggt": "fbca04",
        "evaluation": "d93f0b",
        "metrics": "d93f0b",
        "comparison": "d93f0b",
        "automation": "0e8a16",
        "colmap": "1d76db",
        "data-integration": "1d76db",
        "optimization": "fbca04",
        "scaling": "fbca04",
        "testing": "d93f0b",
        "failure-analysis": "d93f0b",
        "research": "5319e7",
        "method-development": "5319e7",
        "implementation": "5319e7",
        "visualization": "b60205",
        "tools": "b60205",
        "analysis": "5319e7",
        "documentation": "0e8a16",
        "collaboration": "0e8a16",
        "publication": "5319e7",
        "benchmarking": "fbca04",
        "stretch-goal": "c2e0c6",
    }
    
    # Create all labels first
    all_labels = set()
    for issue in issues:
        all_labels.update(issue.get("labels", []))
    
    label_objects = {}
    for label_name in all_labels:
        color = label_colors.get(label_name, "0e8a16")
        label_objects[label_name] = get_or_create_label(repo, label_name, color)
    
    # Create milestones
    milestone_names = set(issue.get("milestone") for issue in issues if issue.get("milestone"))
    milestone_objects = {}
    for milestone_name in milestone_names:
        milestone_objects[milestone_name] = get_or_create_milestone(repo, milestone_name)
    
    # Create issues
    for issue_data in issues:
        title = issue_data["title"]
        
        if dry_run:
            print(f"[DRY RUN] Would create issue: {title}")
            continue
        
        try:
            # Check if issue already exists
            existing_issues = list(repo.get_issues(state="all"))
            if any(issue.title == title for issue in existing_issues):
                print(f"⚠️  Skipping '{title}' - already exists")
                skipped.append(title)
                continue
            
            # Prepare issue parameters
            issue_params = {
                "title": title,
                "body": issue_data["body"],
                "labels": [label_objects[label] for label in issue_data.get("labels", [])]
            }
            
            # Add milestone if specified
            if issue_data.get("milestone"):
                issue_params["milestone"] = milestone_objects[issue_data["milestone"]]
            
            # Add assignee if specified (and not None)
            assignee = issue_data.get("assignee")
            if assignee:
                try:
                    user = repo.owner.get_repo(repo.name).get_user(assignee)
                    issue_params["assignee"] = user
                except:
                    print(f"⚠️  Warning: Could not find assignee '{assignee}'. Creating issue without assignee.")
            
            # Create the issue
            issue = repo.create_issue(**issue_params)
            print(f"✅ Created issue #{issue.number}: {title}")
            created.append((issue.number, title))
            
        except Exception as e:
            print(f"❌ Error creating issue '{title}': {e}")
            errors.append((title, str(e)))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Created: {len(created)} issues")
    if skipped:
        print(f"Skipped: {len(skipped)} issues (already exist)")
    if errors:
        print(f"Errors: {len(errors)} issues")
    print("="*60)
    
    return created, skipped, errors


def main():
    parser = argparse.ArgumentParser(
        description="Create GitHub issues for NeRF + VGGT research project"
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Repository in format 'owner/repo' (e.g., 'username/nerf-project')"
    )
    parser.add_argument(
        "--token",
        help="GitHub personal access token"
    )
    parser.add_argument(
        "--token-file",
        help="File containing GitHub personal access token (one line)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be created without actually creating issues"
    )
    args = parser.parse_args()
    
    # Get GitHub token
    token = args.token
    if not token and args.token_file:
        try:
            with open(args.token_file, 'r') as f:
                token = f.read().strip()
        except FileNotFoundError:
            print(f"Error: Token file '{args.token_file}' not found")
            sys.exit(1)
    
    if not token:
        print("Error: Must provide --token or --token-file")
        sys.exit(1)
    
    issues = ISSUES.copy()
    
    try:
        # UPDATED AUTHENTICATION METHOD
        auth = Auth.Token(token)
        g = Github(auth=auth)
        
        # Verify the user first (helps debug token issues)
        user = g.get_user()
        print(f"Authenticated as: {user.login}")

        # Get the repo
        repo = g.get_repo(args.repo)
        print(f"Connected to repository: {repo.full_name}")

    except GithubException as e:
        print(f"Error connecting: {e}")
        # Add a hint for 404s
        if e.status == 404:
            print("\nHint: A 404 error usually means:")
            print("1. The repository name is spelled incorrectly.")
            print("2. The repository is PRIVATE and your token is missing the 'repo' scope.")
            print("3. Your token doesn't have access to the organization.")
            
            # Try to help debug by checking organization access
            try:
                org_name = args.repo.split('/')[0]
                if org_name != user.login:  # Only check if it's an org, not personal repo
                    print(f"\nAttempting to check access to organization '{org_name}'...")
                    try:
                        org = g.get_organization(org_name)
                        print(f"✓ Organization '{org_name}' exists")
                        # Try to list repos (might fail if no access)
                        try:
                            repos = list(org.get_repos())  # Get all repos
                            print(f"✓ You have access to organization. Found {len(repos)} repositories:")
                            for r in repos:
                                print(f"  - {r.full_name}")
                            print(f"\nLooking for repository: {args.repo}")
                            # Check if repo exists in the list
                            repo_names = [r.full_name for r in repos]
                            if args.repo not in repo_names:
                                print(f"⚠ Repository '{args.repo}' not found in accessible repositories.")
                                
                                # Search for similar repository names
                                search_term = args.repo.split('/')[-1].lower()
                                similar_repos = [r for r in repo_names if search_term in r.lower() or 'nerf' in r.lower() or 'jhapl' in r.lower()]
                                if similar_repos:
                                    print(f"\n💡 Found {len(similar_repos)} repositories with similar names:")
                                    for r in similar_repos:
                                        print(f"  - {r}")
                                
                                print("\n  This might mean:")
                                print("  - The repository name is incorrect (check capitalization/spelling above)")
                                print("  - The repository doesn't exist yet (you may need to create it first)")
                                print("  - You don't have read access to this specific repository")
                                print("  - The repository might be in a different organization")
                        except Exception as repo_err:
                            print(f"⚠ Could not list repositories: {repo_err}")
                            print("  This suggests you might not have read access to the organization's repositories.")
                    except GithubException as org_err:
                        if org_err.status == 404:
                            print(f"✗ Organization '{org_name}' not found or you don't have access")
                        else:
                            print(f"✗ Error accessing organization: {org_err}")
            except Exception as debug_err:
                print(f"Could not perform additional debugging: {debug_err}")
        sys.exit(1)
    except Exception as e:
        print(f"Error connecting: {e}")
        sys.exit(1)
    
    # Create issues
    create_issues(repo, issues, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

