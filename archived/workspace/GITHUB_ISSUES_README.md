# GitHub Issues Setup Guide

This directory contains scripts and documentation for creating GitHub issues for the NeRF + VGGT research project.

## Files

- `github_issues_list.md` - Human-readable list of all issues with full descriptions
- `create_github_issues.py` - Python script to create issues in GitHub repository
- `assignee_mapping.json.example` - Template for mapping student roles to GitHub usernames
- `requirements_github_issues.txt` - Python dependencies for the script

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_github_issues.txt
```

### 2. Get GitHub Personal Access Token

1. Go to GitHub Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Generate a new token with `repo` scope
3. Save the token securely (you'll need it in the next step)

### 3. Run the Script

**Dry run (preview what will be created):**
```bash
python create_github_issues.py \
  --repo owner/repo-name \
  --token YOUR_GITHUB_TOKEN \
  --dry-run
```

**Actually create the issues:**
```bash
python create_github_issues.py \
  --repo owner/repo-name \
  --token YOUR_GITHUB_TOKEN
```

**Using a token file (more secure):**
```bash
echo "YOUR_GITHUB_TOKEN" > .github_token
chmod 600 .github_token

python create_github_issues.py \
  --repo owner/repo-name \
  --token-file .github_token
```

## Issue Distribution

Total: 22 issues covering all aspects of the project:

- Infrastructure and setup
- Data preprocessing and integration
- Baseline model training (NeRF and VGGT)
- Evaluation and comparison
- Stress testing and failure analysis
- Method improvement and innovation
- Documentation and publication

## Issue Structure

Each issue includes:
- Clear title and human-readable description (paragraph format)
- Labels (for filtering and organization)
- Milestone (week-based timeline)

Issues are written in a natural, conversational style that focuses on what needs to be contributed to the GitHub repository (code, scripts, documentation, etc.).

## Labels

The script automatically creates labels with color coding:
- **Green**: Setup, infrastructure, documentation
- **Blue**: Data, preprocessing, integration
- **Yellow**: Training, baseline, optimization
- **Red**: Evaluation, testing, failure analysis
- **Purple**: Research, method development, publication
- **Gray**: Stretch goals

## Milestones

Issues are organized by weekly milestones:
- Week 1: Initial setup
- Week 2-3: Infrastructure and data preparation
- Week 4-6: Baseline training
- Week 7-8: Evaluation and comparison
- Week 9-10: Method improvement
- Week 11-12: Documentation and publication

## Troubleshooting

### Issue already exists
The script will skip issues that already exist (matching by title). If you need to recreate them, delete the existing issues first.


### Permission errors
Make sure your GitHub token has `repo` scope and you have write access to the repository.

### Rate limiting
GitHub API has rate limits. If you hit them, wait a few minutes and try again. The script will show which issues were created before hitting the limit.

## Customization

To modify issues before creating them:
1. Edit the `ISSUES` list in `create_github_issues.py`
2. Or modify `github_issues_list.md` and manually create issues

## Next Steps

After creating the issues:
1. Review all issues in the GitHub repository
2. Assign issues to team members as appropriate
3. Create project board or kanban to track progress
4. Set up issue templates for bugs and feature requests
5. Schedule regular team sync meetings to review progress

