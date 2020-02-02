Implementing Predict Types
================

## Predict Types

In `mlr3` learners have `predict_type` and `predict_types` fields.

``` r
learn = lrn("surv.coxph")
learn$predict_type
#> [1] "distr"
learn$predict_types
#> [1] "distr" "crank" "lp"
```

In `mlr3proba`, `predict_type` is ignored. All learners return as many
predict types as possible. The four possibilities are `lp`, `crank`,
`response`, and `distr`.

  - `lp` - Linear Predictor. Also known as the ‘link’ or sometimes
    ‘prognostic index’ of a model. Many linear survival models can be
    represented as a GLM in the form \(\mathbb{E}[Y] = \beta X\), where
    \(\beta\) are the model coefficients and \(X\) are the features. The
    linear predictor is given by \(\hat{\beta} X\), where
    \(\hat{\beta}\) is the fitted model coefficients.
  - `crank` - Continuous Ranking. Many survival models make a ‘relative
    risk’ prediction. These predictions are a single number that compare
    the observations within a sample for their relative risk to each
    other of the event taking place. For example a relative risk of
    \(2\) for patient \(i\) patient, and \(1\) for patient \(j\),
    implies that \(i\) is more likely to die. The exact value of the
    prediction does not matter, only the ranking.
  - `response` - Survival Time. Some (very few) learners can make a
    prediction of the survival time as a single number (i.e. not a
    distribution). This may have to be transformed from an `lp`.
  - `distr` - Survival Distribution. Optimally a survival learner will
    return a survival distribution. This is the probability distribution
    representing the random value, \(T\), which is the time until the
    event occurs. These are implemented using
    [distr6](https://alan-turing-institute.github.io/distr6/).

### Examples

``` r
set.seed(5)
task = tgen("simsurv")$generate(5)

# lp
lrn("surv.coxph")$train(task)$predict(task)$lp
#> [1] -1.2133139  0.1874231  2.6211704 -0.8031067 -0.7921728

# crank
lrn("surv.svm")$train(task)$predict(task)$crank
#> [1] 3.037492 3.039867 2.811582 2.952089 2.994166

# response
lrn("surv.parametric")$train(task)$predict(task)$response
#> [1] 5.534422 2.458467 1.219538 4.765263 4.889596

# distr
lrn("surv.kaplan")$train(task)$predict(task)$distr
#> WeightDisc1 WeightDisc2 ... WeightDisc4 WeightDisc5
```

## What to Return

`mlr3proba` has the strict design principle that only predict types
returned natively by the learner should be returned, and no imputation
should be made in implementation. For example if a learner only returns
`lp`, then it is not our job to create a `distr`, the user can do this
with `distrcompositor`. The `crank` return type is not a ‘usual’ return
type in any package, and was created for `mlr3proba`. Therefore `crank`
is always returned, further details are provided below.

## Implementing lp

Implementing the linear predictor in survival models is straightforward
as most learners return this explictly. For example the Cox
PH

``` r
fit <- survival::coxph(survival::Surv(eventtime, status) ~ ., task$data())
predict(fit,type="lp")
#> [1] -1.2133139  0.1874231  2.6211704 -0.8031067 -0.7921728
```

Different learners use different names to refer to the linear predictor.
Below are some examples

  - `lp`
  - `link`
  - `lin.pred`
  - `risk`
  - `linear`

`risk` should be checked carefully against the relevant documentation,
as it could refer to `lp`, `exp(lp)` or a different risk altogether.

### Example: Cox PH

Implementing `lp` in `surv.coxph` is demonstrated below in the
corresponding `predict_internal` function.

``` r
predict_internal = function(task) {
      newdata = task$data(cols = task$feature_names)
      lp = predict(self$model, type = "lp", newdata = newdata)
      PredictionSurv$new(task = task, lp = lp)
    }
```

## Implementing response

Currently only `surv.parametric` and `surv.svm` can make predictions for
the survival time, although documentation in `surv.svm` makes it unclear
which model returns a survival time, and as such this is not included
for now. Usually, some knowledge of the field is required to return the
survival time as it may not be explictly stated in the documentation.
The example below is with `surv.parametric`, not that only an AFT model
can return `response`, and this is defined as \(exp(lp)\).

### Example: AFT Parametric

Implementing `response` in `surv.parametric` is demonstrated below in
the corresponding `predict_internal` function.

``` r
predict_internal = function(task) {
  pv = self$param_set$get_values(tags = "predict")
  pred = invoke(predict_survreg, object = self$model, task = task, .args = pv)
  
  if(self$param_set$values$type == "aft"){
    return(PredictionSurv$new(task = task, distr = pred$distr, crank = pred$lp, lp = pred$lp,
                              response = exp(pred$lp)))
    
  }
}
```

## Implementing distr

`distr` implementation is more complex as it will depend on the
individual learner. Usually, this will either require the
[WeightedDiscrete](https://alan-turing-institute.github.io/distr6/reference/WeightedDiscrete.html)
distribution or a custom
[Distribution](https://alan-turing-institute.github.io/distr6/articles/webs/custom_distributions.html),
although note that in the custom `Distribution`, `ParameterSet`s can
usually be ignored. In all cases, these are implemented as
[VectorDistribution](https://alan-turing-institute.github.io/distr6/reference/VectorDistribution.html)s.
As the majority of survival learners use a discrete baseline estimator,
`WeightedDiscrete` implementation is the most common case, below is an
example.

### Example: WeightedDiscrete Implementation - Ranger

The example below demonstrates using the `WeightedDiscrete` distribution
in `distr6` to return `distr` in `surv.ranger`.

``` r
predict_internal = function(task) {
      newdata = task$data(cols = task$feature_names)
      fit = predict(object = self$model, data = newdata)
      x = rep(list(data = data.frame(x = fit$unique.death.times, cdf = 0)), task$nrow)
      for(i in 1:task$nrow)
        x[[i]]$cdf = 1 - fit$survival[i, ]

      distr = distr6::VectorDistribution$new(distribution = "WeightedDiscrete", params = x,
                                             decorators = c("CoreStatistics", "ExoticStatistics"))
      
      PredictionSurv$new(task = task, distr = distr)
    }
```

1.  `predict.ranger` returns a discrete survival function by default for
    survival forests
2.  The `WeightedDiscrete` distribution takes a `data.frame` type object
    as the parameters. The `data.frame` should contain a column for the
    `x` values and either a column for the `cdf` or `pdf`. Line 3
    defines \(n\) lists for \(n\) observations in the test set. Each
    list contains a `data.frame` with \(T\) rows corresponding to the
    \(T\) unique time-points in the training data.
3.  Lines 4-5 set the values of the `cdf` for each observation by
    calling the survival function predicted by `predict.ranger`
4.  Lines 7-9 define a `VectorDistribution`. The construction used
    specifies that all distributions in the vector are
    `WeightedDiscrete` distributions, with corresponding parameters `x`.
    The `decorators` part imputes numerical results for the
    distribution, as well as adding analytical results for the survival,
    and hazard functions.

Seeing this in practice:

``` r
learn = lrn("surv.ranger")$train(task)
set.seed(1)
p = learn$predict(task)

# Note that this is a vector of 5 distributions
distr = p$distr
# Extract the first one
adistr = distr[1]
# View the underlying model table (of course a user wouldn't usually do this)
adistr$.__enclos_env__$private$.data
#>           x       cdf       pdf
#> 1: 1.144274 0.1713853 0.1713853
#> 2: 1.439678 0.3450087 0.1736234
#> 3: 2.594023 0.5235853 0.1785766
#> 4: 4.619397 0.6897779 0.1661925
#> 5: 5.000000 0.6897779 0.0000000

# Note how the `x` values correspond with the observed time-points
task$truth()
#> [1] 1.439678  2.594023  1.144274  4.619397  5.000000+
# And the `cdf` corresponds to the predictions from `ranger`
set.seed(1)
1 - predict(learn$model, data = task$data())$survival[1,]
#> [1] 0.1713853 0.3450087 0.5235853 0.6897779 0.6897779
```

## Implementing crank

The final `predict_type` is `crank`. The `crank` return type was created
as many packages return some form of relative risk, or continous ranking
(‘crank’), without making clear if this a well-defined value (e.g. the
linear predictor) or some arbitrary value without meaning that is used
solely as a rank. The `crank` return type captures all these
possibilities by being simply defined as some continous rank used to
represent a relative risk. A `crank` is always returned in `mlr3proba`,
and there are four possible ways to derive it, the list below is in
order of decreasing priority:

1.  If a learner explicitly predicts a continuous rank, then `crank` is
    this prediction. The only example of this that could be found
    to-date is `surv.svm`.
2.  If a learner returns an `lp`, and no other ranking, then `crank =
    lp`.
3.  If a learner returns a `response`, and no `lp`, then `crank =
    response`.
4.  If a learner returns a `distr` and no `response`, then `crank =
    distr$mean()`.

If a user prefers a different method to estimate the `crank`, they can
use the `crankcompositor`.

### Example: Implementing crank directly - surv.svm

This is the simplest case as the learner only returns a continuous
ranking and so is plugged into the prediction object directly.

``` r
    predict_internal = function(task) {
      fit = predict(self$model, newdata = task$data(cols = task$feature_names))
      PredictionSurv$new(task = task, crank = as.numeric(fit$predicted))
    }
```

### Example: crank = lp - surv.coxph

In the case of Cox PH, a linear predictor is returned, and so this is
used for `crank`.

``` r
predict_internal = function(task) {
      newdata = task$data(cols = task$feature_names)
      lp = predict(self$model, type = "lp", newdata = newdata)
      PredictionSurv$new(task = task, lp = lp, crank = lp)
    }
```

### Example: crank = distr$mean - surv.randomForestSRC

Two examples are given for this form of continuous ranking. The first
uses an analytical expression to calculate the distribution’s mean, the
second uses an imputation from `distr6`. As the majority of learners
either return a discrete distribution, or return a continuous one and an
`lp`, there are currently no examples or having to impute the mean, but
this is demonstrated below anyway. The example below uses an analytical
expression in `surv.randomForestSRC`, again only relevant parts of the
code are shown.

``` r
predict_internal = function(task) {
      newdata = task$data(cols = task$feature_names)
      pars = self$param_set$get_values(tags = "predict")
      p = invoke(predict, object = self$model, newdata = newdata, .args = pars)
      
      x = rep(list(data = data.frame(x = self$model$time.interest, cdf = 0)), task$nrow)
      for(i in 1:task$nrow)
        x[[i]]$cdf = cdf[i, ]

      crank = as.numeric(sapply(x, function(y) sum(y[,1] * c(y[,2][1], diff(y[,2])))))

      PredictionSurv$new(task = task, crank = crank)

    }
```

Note that the `crank` does not use a `distr6` object, instead it
explictly calculates the mean. The `WeightedDiscrete` distribution could
do this with the implemented `mean` method, but the above is much more
efficient.

``` r
p = lrn("surv.randomForestSRC")$train(task)$predict(task)
p$crank
#> [1] 1.72578 1.72578 1.72578 1.72578 1.72578
p$distr$mean()
#>    WeightDisc1 WeightDisc2 WeightDisc3 WeightDisc4 WeightDisc5
#> 1:     1.72578     1.72578     1.72578     1.72578     1.72578
```

If a numerical imputation of the mean is required, then make sure the
distribution has been constructed with the `CoreStatistics` decorator.

``` r
p$distr$decorators()
#> [1] "CoreStatistics"   "ExoticStatistics"

# Demonstrating decorators with another distribution in distr6
b <- distr6::Binomial$new()
b$survival(1)
#> Error in eval(expr, envir, enclos): attempt to apply non-function
distr6::decorate(b, "ExoticStatistics")
#> b is now decorated with ExoticStatistics
#> Binom(prob = 0.5, size = 10)
b$survival(1)
#> [1] 0.9892578
```
