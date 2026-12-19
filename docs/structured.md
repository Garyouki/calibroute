# Audit JSON extraction

Import `structured_record` from `calibroute.adapters`. For example,
`row = structured_record("a", 0.92, '{"qty":2}', '{"qty":2,"unit":"kg"}')`
creates an incorrect prediction with `missing_fields` set to `["unit"]` in
`row.metadata`. Pass these records to `audit_records` or fit a policy on a
separate labeled validation set.

Confidence describes the entire object. Correctness requires the same keys
and values after parsing and serializing with sorted keys. Whitespace and
object order are ignored. Array order matters, and true, 1 and 1.0 are distinct.
Python floating-point precision applies. Top-level field results are diagnostic.

Malformed predictions, duplicate keys, nonfinite numbers and non-object
outputs count as errors. Invalid references stop evaluation. Choose this
label definition only when exact object equality matches your task.
