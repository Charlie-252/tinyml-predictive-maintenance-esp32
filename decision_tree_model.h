#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class DecisionTree {
                public:
                    /**
                    * Predict class for features vector
                    */
                    int predict(float *x) {
                        if (x[10] <= 2.364784836769104) {
                            if (x[9] <= 2.5406339168548584) {
                                if (x[8] <= -1.3435165286064148) {
                                    if (x[2] <= -0.8780010044574738) {
                                        if (x[8] <= -1.4436092972755432) {
                                            return 1;
                                        }

                                        else {
                                            if (x[1] <= 0.6367541551589966) {
                                                return 1;
                                            }

                                            else {
                                                return 0;
                                            }
                                        }
                                    }

                                    else {
                                        if (x[9] <= -2.5565428733825684) {
                                            return 1;
                                        }

                                        else {
                                            if (x[4] <= 1.610984742641449) {
                                                return 0;
                                            }

                                            else {
                                                return 0;
                                            }
                                        }
                                    }
                                }

                                else {
                                    if (x[9] <= -2.601121425628662) {
                                        return 1;
                                    }

                                    else {
                                        if (x[4] <= 1.4857093691825867) {
                                            if (x[1] <= -0.5782046914100647) {
                                                return 0;
                                            }

                                            else {
                                                return 0;
                                            }
                                        }

                                        else {
                                            if (x[9] <= 0.8142638504505157) {
                                                return 0;
                                            }

                                            else {
                                                return 0;
                                            }
                                        }
                                    }
                                }
                            }

                            else {
                                return 1;
                            }
                        }

                        else {
                            if (x[5] <= -0.20929592847824097) {
                                if (x[3] <= 2.0687735080718994) {
                                    if (x[4] <= 2.13557505607605) {
                                        return 0;
                                    }

                                    else {
                                        return 1;
                                    }
                                }

                                else {
                                    return 1;
                                }
                            }

                            else {
                                return 1;
                            }
                        }
                    }

                    /**
                    * Predict readable class name
                    */
                    const char* predictLabel(float *x) {
                        return idxToLabel(predict(x));
                    }

                    /**
                    * Convert class idx to readable name
                    */
                    const char* idxToLabel(uint8_t classIdx) {
                        switch (classIdx) {
                            case 0:
                            return "Normal";
                            case 1:
                            return "Failure";
                            default:
                            return "Houston we have a problem";
                        }
                    }

                protected:
                };
            }
        }
    }