# cov5 campaign runners

The two scripts that scored the live release bytes on new model families
and recorded the failure boundaries (results and disclosures in
`../../EVIDENCE.md`, cov5 section). Each asserts the release ZIP digest
and the frozen corpus digest before its first leg; the follow-up runner
retries the template-less family with its instruct checkpoint.
