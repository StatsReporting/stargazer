import unittest

from stargazer import LineLocation, ManualResults, Stargazer
from stargazer.stargazer import Stargazer as LegacyStargazer


class ManualResultsTestCase(unittest.TestCase):
    def test_public_import_and_coefficient_only_table(self):
        self.assertIs(Stargazer, LegacyStargazer)
        table = Stargazer([ManualResults({"x": 0})])
        table.add_line("Controls", ["No"], location=LineLocation.FOOTER_BOTTOM)

        html = table.render_html()
        latex = table.render_latex()
        self.assertIn('x</td><td>0.000</td>', html)
        self.assertIn(' x & 0.000 ', latex)
        self.assertIn('Controls', html)
        self.assertIn('Controls', latex)
        self.assertNotIn('Dependent variable', html)
        self.assertNotIn('Dependent variable', latex)
        self.assertNotIn('()', html)
        self.assertNotIn('()', latex)

    def test_named_and_positional_columns_align_by_term(self):
        base = ManualResults(
            {"x": 2, "y": 1}, std_errors={"y": 0.1, "x": 0.2},
            p_values={"x": 0.0, "y": float("nan")}, r2=0, nobs=20,
        )
        controls = ManualResults(
            [1.1, 0.3], terms=["y", "z"], std_errors=[None, 0.4],
        )
        table = Stargazer([base, controls])

        html = table.render_html()
        self.assertIn('x</td><td>2.000<sup>***</sup></td><td></td>', html)
        self.assertIn('y</td><td>1.000</td><td>1.100</td>', html)
        self.assertIn('z</td><td></td><td>0.300</td>', html)
        self.assertIn('<td>(0.100)</td><td></td>', html)
        self.assertIn('Observations</td><td>20</td><td></td>', html)
        self.assertIn('R<sup>2</sup></td><td>0.000</td><td></td>', html)

        latex = table.render_latex()
        self.assertIn(' x & 2.000$^{***}$ & ', latex)
        self.assertIn(' y & 1.000 & 1.100 ', latex)
        self.assertIn(' z & & 0.300 ', latex)
        self.assertIn('& (0.100) & ', latex)
        self.assertIn(' Observations & 20 & ', latex)
        self.assertIn(' $R^2$ & 0.000 & ', latex)

    def test_supplied_confidence_intervals(self):
        table = Stargazer([
            ManualResults(
                {"x": 1}, std_errors={"x": 0.1},
                confidence_intervals={"x": (0.8, 1.3)},
                dependent_variable="outcome",
            ),
            ManualResults({"x": 2}, dependent_variable="outcome"),
        ])
        self.assertIn('(0.100)', table.render_html())
        table.show_confidence_intervals(True)

        html = table.render_html()
        latex = table.render_latex()
        self.assertIn('Dependent variable: outcome', html)
        self.assertIn('Dependent variable: outcome', latex)
        self.assertIn('<td>(0.800 , 1.300)</td><td></td>', html)
        self.assertIn('& (0.800 , 1.300) & ', latex)
        self.assertNotIn('(0.100)', html)
        self.assertNotIn('( , )', latex)

    def test_show_header_can_be_toggled_in_both_formats(self):
        table = Stargazer([ManualResults({"x": 1}, nobs=25, dependent_variable="outcome")])
        table.title("Regression results")
        table.table_label = "tab:results"
        table.custom_columns(["Baseline"])
        table.add_line("Top header row", ["Top"], LineLocation.HEADER_TOP)
        table.add_line("Bottom header row", ["Bottom"], LineLocation.HEADER_BOTTOM)
        table.add_line("Body row", ["Kept"])

        for show in (False, True, False):
            table.show_header(show)
            html = table.render_html()
            full_latex = table.render_latex()
            tabular = table.render_latex(only_tabular=True)
            for rendered in (html, full_latex, tabular):
                for heading in ("Dependent variable: outcome", "Baseline", "(1)",
                                "Top header row", "Bottom header row"):
                    self.assertEqual(heading in rendered, show)
                self.assertIn("Observations", rendered)
                self.assertIn("Body row", rendered)

            self.assertIn("<table", html)
            self.assertTrue(html.endswith("</table>"))
            self.assertEqual("Regression results" in html, show)
            self.assertEqual(r"\caption{Regression results}" in full_latex, show)
            self.assertEqual(r"\label{tab:results}" in full_latex, show)
            self.assertIn(r"\begin{table}", full_latex)
            self.assertTrue(full_latex.endswith(r"\end{table}"))
            self.assertNotIn(r"\begin{table}", tabular)
            for latex in (full_latex, tabular):
                self.assertIn(r"\begin{tabular}", latex)
                self.assertIn(r"\end{tabular}", latex)

        table.reset_params()
        self.assertIn("Dependent variable: outcome", table.render_html())

    def test_latex_inserts_one_aligned_blank_row_per_covariate(self):
        table = Stargazer([
            ManualResults({"x": 1, "y": 3}, std_errors={"x": 0.1}),
            ManualResults({"x": 2}, std_errors={"x": 0.2}),
        ])
        spacer = '  & & ' + r'\\' + '\n'
        self.assertNotIn(spacer, table.render_latex())
        for show_precision in (True, False):
            table.show_precision = show_precision
            latex = table.render_latex(insert_empty_rows=True)
            self.assertEqual(latex.count(spacer), 2)
            self.assertIn(r' x & 1.000 & 2.000 \\', latex)
            self.assertIn(r' y & 3.000 & \\', latex)
            self.assertEqual('(0.100)' in latex, show_precision)

    def test_rejects_invalid_inputs(self):
        cases = [
            ([1], {}, "requires terms"),
            ([1], {"terms": ["x", "y"]}, "same length"),
            ([1, 2], {"terms": ["x", "x"]}, "duplicate terms"),
            ({"": 1}, {}, "nonempty string"),
            ({"x": 1}, {"terms": ["y"]}, "match the coefficient names"),
            ({}, {}, "at least one term"),
            ({"x": float("nan")}, {}, "finite number"),
            ({"x": 1}, {"std_errors": {"y": 0.2}}, "unknown terms"),
            ({"x": 1}, {"std_errors": {"x": -0.2}}, "at least 0"),
            ({"x": 1}, {"p_values": {"x": 1.1}}, "at most 1"),
            ({"x": 1}, {"confidence_intervals": {"x": (2, 1)}}, "lower <= upper"),
            ({"x": 1}, {"confidence_intervals": {"x": (None, 1)}}, "lower <= upper"),
            ({"x": 1}, {"nobs": 2.5}, "whole number"),
        ]
        for coefficients, kwargs, message in cases:
            with self.subTest(coefficients=coefficients, kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    ManualResults(coefficients, **kwargs)
