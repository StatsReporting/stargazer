import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from stargazer import LineLocation, ManualResults, Stargazer


class StargazerTestCase(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(list(zip(range(9), range(0, 18, 2))),  columns =['a', 'b'])
        self.est1 = smf.ols('a ~ 0 + b', self.df).fit()
        self.est2 = smf.ols('a ~ 1 + b', self.df).fit()
        self.stargazer = Stargazer([self.est1, self.est2])

    def test_add_line(self):
        # too few arguments
        self.assertRaises(AssertionError, self.stargazer.add_line, '', [0])

        # wrong location
        self.assertRaises(ValueError, self.stargazer.add_line, '', [0, 0], 'wrong')

        # correct usage
        for loc in LineLocation:
            self.stargazer.add_line(f'test {loc.value}', ['N/A', 'N/A'], loc)
        latex = self.stargazer.render_latex()
        for loc in LineLocation:
            self.assertIn(f' test {loc.value} & N/A & N/A \\', latex)

    def test_render_latex(self):
        # test escaping
        self.stargazer.rename_covariates({'b': 'b_'})
        self.assertIn(' b_ ', self.stargazer.render_latex())
        self.assertIn(r' b\_ ', self.stargazer.render_latex(escape=True))

    def test_manual_results_match_a_fitted_model(self):
        sample = self.df.assign(a=self.df.a + [1, -1, 0, 3, 1, 0, -2, 1, 2])
        fitted = smf.ols('a ~ b', sample).fit()
        intervals = fitted.conf_int()
        manual = ManualResults(
            fitted.params,
            std_errors=fitted.bse.iloc[::-1],
            p_values=fitted.pvalues.iloc[::-1],
            confidence_intervals={name: tuple(row) for name, row in intervals.iterrows()},
            nobs=fitted.nobs,
            r2=fitted.rsquared,
            r2_adj=fitted.rsquared_adj,
            dependent_variable="a",
        )
        reference = Stargazer([fitted])
        converted = Stargazer([manual])
        for show_intervals in (False, True):
            for table in (reference, converted):
                table.show_residual_std_err = False
                table.show_f_statistic = False
                table.show_confidence_intervals(show_intervals)
            self.assertEqual(reference.render_html(), converted.render_html())
            self.assertEqual(reference.render_latex(), converted.render_latex())

        mixed = Stargazer([fitted, ManualResults({"b": 0.5})])
        self.assertIn("F Statistic", mixed.render_html())
        self.assertIn("Residual Std. Error", mixed.render_latex())
        self.assertIn("<td>0.500</td>", mixed.render_html())

    def test_rejects_duplicate_series_index(self):
        with self.assertRaisesRegex(ValueError, "duplicate terms"):
            ManualResults(pd.Series([1, 2], index=["x", "x"]))

    def test_robust_confidence_intervals_follow_fitted_term_order(self):
        response = self.df.a + [1, -1, 0, 3, 1, 0, -2, 1, 2]
        regressors = self.df.assign(z=[2, 0, 1, 5, 1, 4, 3, 8, 6])[["z", "b"]]
        for exog in (regressors, regressors.to_numpy()):
            with self.subTest(exog=type(exog).__name__):
                fit = sm.OLS(response.to_numpy(), sm.add_constant(exog)).fit()
                robust = fit.get_robustcov_results(cov_type="HC3")
                table = Stargazer([fit, robust])
                table.show_confidence_intervals(True)
                html = table.render_html().splitlines()
                latex = table.render_latex().splitlines()
                conventional = np.asarray(fit.conf_int())
                for name, bounds, robust_bounds in zip(
                    fit.model.exog_names, conventional, robust.conf_int()
                ):
                    original = f"({bounds[0]:.3f} , {bounds[1]:.3f})"
                    corrected = f"({robust_bounds[0]:.3f} , {robust_bounds[1]:.3f})"
                    html_row = next(i for i, line in enumerate(html) if f">{name}</td>" in line)
                    latex_row = next(i for i, line in enumerate(latex) if line.startswith(f" {name} & "))
                    self.assertIn(f"<td>{original}</td><td>{corrected}</td>", html[html_row + 1])
                    self.assertIn(f"& {original} & {corrected} ", latex[latex_row + 1])


if __name__ == '__main__':
    unittest.main()
