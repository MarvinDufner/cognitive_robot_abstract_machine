# Fork-specific OpenCode PR reviews

The ``opencode-pr-review.yml`` workflow reviews pull requests authored by ``MarvinDufner`` when both branches are in this repository. It runs GPT-6 Luna first and asks DeepSeek V4 Pro for an independent review when GPT marks the change complex. It updates one review comment as new commits arrive and does not edit the pull request branch.

Add an ``OPENCODE_API_KEY`` Actions secret from the OpenCode Console before relying on the workflow. The key must have access to OpenCode Go models. DeepSeek V4 Pro may also require the Global region to be enabled in the Console privacy settings.

To implement reviewed feedback locally, run ``/address-pr-feedback <PR-number>`` in OpenCode. This is an explicit action; the skill does not modify code automatically after a review is posted.
