/*
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Output FEC model values at key BER levels in JSON format.
 * Used by scripts/validate_fec_consistency.py for C++/Python cross-check.
 */
#include "ns3/fec-model.h"
#include "ns3/boolean.h"
#include "ns3/uinteger.h"

#include <iostream>
#include <iomanip>

using namespace ns3;

int main(int argc, char* argv[])
{
    Ptr<FecModel> fec = CreateObject<FecModel>();
    fec->SetAttribute("N", UintegerValue(544));
    fec->SetAttribute("K", UintegerValue(514));
    fec->SetAttribute("T", UintegerValue(15));
    fec->SetAttribute("Enabled", BooleanValue(true));

    const double bers[] = {0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4};
    const int nBers = sizeof(bers) / sizeof(bers[0]);

    std::cout << "{" << std::endl;
    std::cout << "  \"n\": " << fec->GetN() << "," << std::endl;
    std::cout << "  \"k\": " << fec->GetK() << "," << std::endl;
    std::cout << "  \"t\": " << fec->GetT() << "," << std::endl;
    std::cout << "  \"symbol_error\": [" << std::endl;

    std::cout << std::scientific << std::setprecision(15);
    for (int i = 0; i < nBers; ++i)
    {
        double p_sym = fec->ComputeSymbolErrorProbability(bers[i]);
        std::cout << "    {\"ber\": " << bers[i]
                  << ", \"p_sym\": " << p_sym << "}";
        if (i < nBers - 1) std::cout << ",";
        std::cout << std::endl;
    }

    std::cout << "  ]" << std::endl;
    std::cout << "}" << std::endl;

    return 0;
}