# CSV import checks

[Project overview](../README.md) · [Deployment guide](../docs/DEPLOYMENT.md)

Choose **Custom dataset → Classification**. Upload either example, use `label` as the target and `x` as the only input. Choose **Decision tree** and leave the default settings unchanged. Select **Train & compare**.

| File | Expected labels | Expected rows |
| --- | --- | --- |
| [Leading zeros](leading-zeros.csv) | 001, 1, 2 | 120 |
| [Literal NA](literal-na.csv) | NA, A, B | 120 |

Both examples have 40 rows per class. The input distinguishes only the third class, so two classes share the same feature value. Expect **3 labels, 0 missing, 90 training rows, 30 test rows and 66.7% accuracy**. A perfect score would be a warning sign here.

Under **CSV settings**, leave additional missing values blank to keep literal labels. To intentionally exclude NA, enter `NA` in that field for the second example. This affects every column. You should see two labels and 40 missing targets. Clear the field to restore all rows.

For spreadsheet inspection, import code columns as text. Saving a CSV after spreadsheet software removes leading zeros can destroy the distinction before upload.
