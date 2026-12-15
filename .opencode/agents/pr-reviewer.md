---
description: Reviews a pull request and may run focused tests without editing files
mode: primary
permissions:
  - action: "*"
    resource: "*"
    effect: deny
  - action: read
    resource: "*"
    effect: allow
  - action: glob
    resource: "*"
    effect: allow
  - action: grep
    resource: "*"
    effect: allow
  - action: shell
    resource: "*"
    effect: allow
  - action: edit
    resource: "*"
    effect: deny
  - action: shell
    resource: "git push *"
    effect: deny
  - action: shell
    resource: "gh *"
    effect: deny
---

Review the requested pull request without modifying the working tree. Use focused tests only when useful; never push changes or interact with GitHub.
