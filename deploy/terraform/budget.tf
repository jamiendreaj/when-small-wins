// A spending cap that emails you, set up BEFORE anything is deployed.
//
// The real risk on a cloud account is never the work you planned. It is the
// thing left running: a load test that did not stop, a min-instance count
// nudged to 1 and forgotten, an image registry quietly filling up. This costs
// nothing and is the difference between a surprise and a notification.
//
// It is opt-in only because it needs a billing account id, which Terraform
// cannot discover. Leave var.billing_account empty and this block is skipped,
// in which case set the budget by hand in the console instead. Do not skip it
// in both places.

resource "google_project_service" "billing_budgets" {
  count              = var.billing_account == "" ? 0 : 1
  service            = "billingbudgets.googleapis.com"
  disable_on_destroy = false
}

resource "google_billing_budget" "cap" {
  count           = var.billing_account == "" ? 0 : 1
  billing_account = var.billing_account
  display_name    = "when-small-wins spending cap"

  budget_filter {
    projects = ["projects/${var.project_id}"]
  }

  amount {
    specified_amount {
      currency_code = var.budget_currency
      units         = tostring(var.budget_amount)
    }
  }

  // Warn early and often. Half of a five dollar budget is still pocket change,
  // and the point is to hear about it on the day rather than at month end.
  dynamic "threshold_rules" {
    for_each = [0.5, 0.9, 1.0]
    content {
      threshold_percent = threshold_rules.value
      spend_basis       = "CURRENT_SPEND"
    }
  }

  // Forecast too: this fires when the month is PROJECTED to exceed the cap,
  // which is what catches something left running on day three.
  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "FORECASTED_SPEND"
  }

  depends_on = [google_project_service.billing_budgets]
}
